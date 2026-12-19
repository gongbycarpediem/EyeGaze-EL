"""CPU correctness audit on all TRAIN/VAL masks and real TRAIN model gradients."""
from pathlib import Path
import hashlib,json
import train_full_context_sphere_aligned as t
from sphere_batch_mapping import CAL_KEYS,calibration_fields,calibration_lookup,mapped_ray
from sphere_calibration import tensor_sphere
import numpy as np,torch,cv2

R=Path(__file__).resolve().parent

def main():
    torch.set_num_threads(1);cv2.setNumThreads(1)
    lookup=calibration_lookup();report=t.read(R/'experiments/full_training_inventory.json')
    counts={'train':0,'validation':0};refs={'train':0,'validation':0};spheres=fallbacks=0
    max_ray=max_grad=max_cpu_angle=0.;samples=[]
    for e in report['entries']:
        key=(e['user'],e['eye'])
        if key not in lookup:continue
        meta=lookup[key];role=meta['role']
        with np.load(e['index']) as z:d=dict(z)
        ids=np.flatnonzero((d['subject_role']==role)&d.get('source_readable',np.ones(len(d['index']),bool)))
        original=np.isfinite(d['calibrated_pupil_reference_ray'][ids]).all(1)
        assert np.isfinite(d['geometry_native'][ids][original,:2]).all()
        counts[role]+=len(ids);refs[role]+=int(original.sum())
        fields={k:torch.from_numpy(v) for k,v in calibration_fields(meta,len(ids)).items()}
        data={**fields}
        target=torch.full((len(ids),3),float('nan'))
        valid=torch.from_numpy(np.flatnonzero(original))
        target[valid]=mapped_ray(torch.from_numpy(d['geometry_native'][ids][original,:2].copy()),data,valid)
        assert np.array_equal(torch.isfinite(target).all(1).numpy(),original)
        sp=meta.get('sphere');spheres+=int(sp is not None);fallbacks+=int(sp is None)
        selected=valid[torch.linspace(0,len(valid)-1,min(32,len(valid))).long()]
        # Nonzero residual makes gradient parity informative, including horizon points.
        x=torch.from_numpy(d['geometry_native'][ids[selected],:2].copy()).float()+torch.tensor([.37,-.21])
        x.requires_grad_(True);batch=mapped_ray(x,data,selected)
        ref=tensor_sphere(x,sp) if sp else t.tensor_ray(x,fields['mean'][selected],fields['scale'][selected],fields['weight'][selected])
        # CPU scalar division and CUDA reciprocal multiplication round differently
        # near the sphere horizon. Compare angular effect, then check gradients
        # against the same reciprocal arithmetic used by downstream pooled SNN.
        map_angle=float(t.angle(batch,ref).max());max_cpu_angle=max(max_cpu_angle,map_angle)
        assert map_angle<.01,(key,map_angle)
        if sp:
            q=(x-x.new_tensor(sp['offset']))*(1./sp['scale'])
            q=q/torch.sqrt((q*q).sum(1,keepdim=True).clamp_min(1.))
            z=sp['sign']*torch.sqrt((1-(q*q).sum(1,keepdim=True)).clamp_min(0)+1e-6)
            ref=t.F.normalize(torch.cat([q,z],1)@x.new_tensor(sp['rotation']),dim=1)
        torch.testing.assert_close(batch,ref,atol=2e-6,rtol=2e-5)
        grad1=torch.autograd.grad((batch*torch.tensor([.2,-.4,.7])).sum(),x,retain_graph=True)[0]
        grad2=torch.autograd.grad((ref*torch.tensor([.2,-.4,.7])).sum(),x)[0]
        assert torch.isfinite(grad1).all() and torch.isfinite(grad2).all()
        torch.testing.assert_close(grad1,grad2,atol=1e-5,rtol=1e-4)
        max_ray=max(max_ray,float((batch-ref).abs().max()));max_grad=max(max_grad,float((grad1-grad2).abs().max()))
        if role=='train':
            native=np.load(e['native_images'],mmap_mode='r')
            take=selected[:4].numpy()
            samples.append(dict(images=np.stack([cv2.resize(native[int(ids[i])],(96,64),interpolation=cv2.INTER_AREA) for i in take]),
                geometry=d['geometry_native'][ids[take]],fields=calibration_fields(meta,len(take))))
    assert counts=={'train':261663,'validation':41969} and len(lookup)==44
    assert spheres==42 and fallbacks==2
    ck=torch.load(R/'experiments/full_real_anchor_context_warm_joint/best.pt',map_location='cpu',weights_only=False)
    model=t.Anchor();model.load_state_dict(ck['model'],strict=True)
    images=torch.from_numpy(np.concatenate([s['images'] for s in samples])[:,None]).float()/255
    geometry=torch.from_numpy(np.concatenate([s['geometry'] for s in samples])).float()
    data={k:torch.from_numpy(np.concatenate([s['fields'][k] for s in samples])) for k in CAL_KEYS}
    ids=torch.arange(len(images));o=model(images);target=mapped_ray(geometry[:,:2],data,ids).detach()
    rays=mapped_ray(o['center'],data,ids)
    shape=(t.shape_log(geometry)-ck['shape_mean'])/ck['shape_std']
    loss=25*(rays-target).square().sum(1).mean()-(t.heatmap(geometry[:,:2])*o['logits'].float().log_softmax(1)).sum(1).mean()
    loss+=.1*t.F.smooth_l1_loss(o['shape'],shape)+.2*t.F.cross_entropy(o['quality'],torch.zeros(len(images),dtype=torch.long))
    loss.backward();assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    gradient_norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.));assert gradient_norm>0
    hashes={p:hashlib.sha256((R/p).read_bytes()).hexdigest() for p in ['sphere_batch_mapping.py','train_full_context_sphere_aligned.py','train_full_hybrid_sphere_aligned.py','prepare_sphere_aligned_cache.py','replay_sphere_aligned.py']}
    t.save(R/'experiments/sphere_aligned_preflight.json',dict(passed=True,frames=counts,reference_valid=refs,sphere_streams=spheres,fallback_streams=fallbacks,
        original_reference_mask_preserved=True,ray_max_abs_diff=max_ray,gradient_max_abs_diff=max_grad,CPU_scalar_division_map_max_angle_deg=max_cpu_angle,
        real_TRAIN_gradient_examples=len(images),gradient_norm=gradient_norm,full_training=False,test_opened=False,source_sha256=hashes))
    print(json.dumps(dict(passed=True,frames=counts,reference_valid=refs,spheres=spheres,fallbacks=fallbacks,gradient_examples=len(images))))

if __name__=='__main__':main()

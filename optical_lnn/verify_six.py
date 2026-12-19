"""Rebuild six development predictions and independently verify the angular metric."""
from pathlib import Path
import json
import numpy as np
import torch
from explore_symmetry import SymLiquid, SymSpec, MotionLiquid, MotionSpec, Pool
from optical_data import SOURCE, Data, VAL, digest
from native_crops import CACHE, local32
from fit_optical import HERE, save
from audit_liquid import audit

ROOT = HERE / "frontier"
SEEDS = (3407, 3408, 3409)


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-12)


def ray64(d,xy):
    xy=np.asarray(xy,dtype=np.float64)
    b={k:d.y[k][d.va].numpy().astype(np.float64) for k in d.f500.CAL_KEYS}
    q=(xy-b['sphere_offset'])*b['sphere_inverse_scale']
    q=q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1.)
    z=b['sphere_sign']*np.sqrt(np.maximum(1.-(q*q).sum(1,keepdims=True),0.)+1e-6)
    s=np.einsum('ni,nij->nj',np.c_[q,z],b['sphere_rotation'])
    x,y=((xy-b['mean'])/b['scale']).T
    poly=np.stack([x*x,x*y,y*y,x,y,np.ones_like(x)],1)
    r=np.c_[np.einsum('ni,nij->nj',poly,b['weight']),np.ones(len(x))]
    return unit(np.where(b['sphere_valid'][:,None]>0,s,r))


def angle64(a,b):
    a,b=unit(a.astype(np.float64)),unit(b.astype(np.float64))
    return np.degrees(2*np.arctan2(np.linalg.norm(a-b,axis=1),np.linalg.norm(a+b,axis=1)))


def metrics(d, center):
    v=d.va
    y={k:d.y[k][v].numpy() for k in ('user','reference','geometry','motion')}
    e=angle64(ray64(d,center), y['reference'])
    ok=np.isfinite(y['reference']).all(1)
    assert np.array_equal(np.isfinite(e),ok) and ok.sum()==39020
    dist=np.linalg.norm(np.asarray(center)-y['geometry'][:,:2],axis=-1)
    rows=[]
    for u in VAL:
        m=ok&(y['user']==u)
        rows.append(dict(user=u,n=int(m.sum()),all_deg=float(e[m].mean()),
            high_deg=float(e[m&(y['motion']>=d.high)].mean()),
            legacy_deg=float(e[m&d.legacy.numpy()].mean()),pixel=float(dist[m].mean()),
            median=float(np.median(e[m])),p95=float(np.percentile(e[m],95)),
            gt2=float((e[m]>2).mean())))
    report={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ('n','user')}
    report.update(micro_deg=float(e[ok].mean()),per_user=rows)
    return report,e


def window_check(gpu,length):
    keys,gap,active=(a.cpu() for a in gpu.window(length))
    d=gpu.d
    for k in ('user','eye','split'):
        assert (d.y[k][keys]==d.y[k][:,None]).all()
    ages=d.y['index'][:,None]-d.y['index'][keys]
    assert (ages>=0).all() and ((ages==torch.arange(length-1,-1,-1))|~active).all()
    assert (d.y['timestamp'][keys]<=d.y['timestamp'][:,None]).all()
    assert (gap>=0).all() and (gap<=2.5).all() and active[:,-1].all()


@torch.no_grad()
def verify_inputs(d,gpu):
    from inference_cached_ssm import freeze_spatial_kernels
    model=d.f500.make('ssm').cuda().eval()
    w=torch.load(SOURCE/'experiments/ssm/best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(w['model'])
    model=freeze_spatial_kernels(model)
    small=np.load(SOURCE/'data/images96.npy',mmap_mode='r')
    diff=np.zeros(2)
    for n in np.unique(d.va.numpy()//128):
        sl=slice(n*128,(n+1)*128)
        out=model(torch.from_numpy(np.array(small[sl])).cuda().float()/255.)
        diff=np.maximum(diff,[(out['center']-gpu.center[sl]).abs().max().item(),
                            (out['quality'].softmax(1)-gpu.base[sl,50:]).abs().max().item()])
    assert diff[0]<.002 and diff[1]<.0001,diff
    old=SOURCE.parent/'Eye_gaze_v0.9.499/data'
    worst=0.
    for u in VAL:
        for eye in (0,1):
            name=f'user{u}_eye{eye}'
            pos=d.va[(d.y['user'][d.va]==u)&(d.y['eye'][d.va]==eye)].numpy()
            with np.load(old/'full_training'/(name+'.npz')) as z:
                role=z['subject_role']
                ids=np.flatnonzero((role=='validation')&z.get('source_readable',np.ones(len(role),bool)))
                for k,l in [('timestamp','timestamp_us'),('index','index')]:
                    assert np.array_equal(d.y[k][pos],z[l][ids])
                assert np.array_equal(d.y['geometry'][pos],z['geometry_native'][ids],equal_nan=True)
            ims=np.load(old/'full_images'/(name+'.npy'),mmap_mode='r')
            for b in range(0,len(ids),256):
                s=slice(b,b+256)
                hi=torch.from_numpy(ims[ids[s]]).cuda().unsqueeze(1)
                i=torch.as_tensor(pos[s],device='cuda')
                worst=max(worst,(local32(hi,gpu.center[i])-gpu.patch[i]).abs().max().item())
    assert worst==0.,worst
    return dict(n=len(d.va),backbone_epoch=w['epoch'],center_max_px=diff[0],
                quality_max=diff[1],patch_max=worst)


@torch.no_grad()
def main():
    ROOT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    d=Data(SOURCE.resolve())
    gpu=Pool(d,SOURCE,lambda:None)
    sha=digest(CACHE/'native.npy')
    gpu.patch=torch.from_numpy(np.load(CACHE/'native.npy')).cuda()
    gpu.effects=torch.zeros(len(d.x),3,dtype=torch.long,device='cuda')
    window_check(gpu,4)
    centers,rows=[],[]
    for root,name,C,S in [('motion','reflect4',MotionLiquid,MotionSpec),
                            ('symmetry','plain_reflect4_fixed',SymLiquid,SymSpec)]:
        for s in SEEDS:
            p=HERE/(root+'_runs')/f'{name}_{s}'
            row,cached=audit(d,p)
            w=torch.load(p/'best.pt',weights_only=True,map_location='cpu')
            spec=S(**w['spec'])
            assert not spec.repeat and spec.cache_hash==sha
            assert spec.driver_hash==digest(HERE/f'explore_{root}.py')
            assert torch.equal(w['mean'],d.mean) and torch.equal(w['scale'],d.scale)
            model=C(spec).cuda().eval()
            model.load_state_dict(w['model'])
            c=torch.cat([model(*gpu.inputs(i.cuda(),spec)) for i in d.va.split(512)]).cpu()
            err=(c-cached).abs().max().item()
            assert err<.0003
            centers.append(c)
            rows.append(dict(name=name,seed=s,epoch=row['epoch'],sha=row['weights_hash'],
                             cache_max_px=err,all_deg=row['val']['all_deg']))
    avg=torch.stack(centers).mean(0)
    score=d.score(avg,d.x[d.va,50:])
    prior=json.loads((HERE/'lnn_results.json').read_text())['uniform_six']['history']
    assert score==prior
    double,errors=metrics(d,np.mean(np.stack(centers),axis=0,dtype=np.float64))
    assert abs(double['all_deg']-score['all_deg'])<1e-5
    target=angle64(ray64(d,d.y['geometry'][d.va,:2]),d.y['reference'][d.va].numpy())
    print('fp32',score['all_deg'],'fp64',double['all_deg'],'micro',double['micro_deg'],flush=True)
    report=dict(test_opened=False,models=rows,prior_equal=True,fp32=score,fp64=double,
                train_val_window_checks=True,reference_remap_mean_deg=float(np.nanmean(target)),
                reference_remap_max_deg=float(np.nanmax(target)))
    save(ROOT/'verify_six.json', report)
    np.savez_compressed(ROOT/'six_centers.npz',centers=torch.stack(centers),error64=errors)
    report['inputs']=verify_inputs(d,gpu)
    save(ROOT/'verify_six.json',report)
    print(report['inputs'])


if __name__=='__main__':
    main()

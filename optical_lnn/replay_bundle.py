"""Rebuild both six-head ensembles from images, weights and clock metadata.

No training checkpoints, center predictions or extracted image features are read
by the heads. Run from the unpacked archive with the original F500/F499 projects.
"""
import numpy as np
import torch
from verify_six import SymSpec,SymLiquid,MotionSpec,MotionLiquid,local32,digest,metrics
from frontier_replay import ROOT,SEEDS,VAL,SOURCE,Data,load,save,Fusion,compress
from fusion_lnn import FusionSpec
from rim_lnn import boundary
from pupil_evidence import features
from second_look import second
from liquid_optical import IMAGE_SHA


def windows(user,eye,index,ts,length):
    """Independent construction from VAL stream keys. Never cross a reset."""
    cont=(user[1:]==user[:-1])&(eye[1:]==eye[:-1])&(np.diff(index)==1)
    cont &= (np.diff(ts)>0)&(np.diff(ts)<=100000)
    first=np.maximum.accumulate(np.where(np.r_[True,~cont],np.arange(len(user)),0))
    keys=np.arange(len(user))[:,None]-np.arange(length-1,-1,-1)[None,:]
    live=keys>=first[:,None]
    keys=np.maximum(keys,first[:,None])
    gap=np.diff(ts[keys],axis=1,prepend=ts[keys[:,0]][:,None]).astype('float32')/40000.
    return tuple(torch.as_tensor(a,device='cuda') for a in (keys,gap,live))


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    d=Data(SOURCE.resolve())
    from inference_cached_ssm import freeze_spatial_kernels
    w=torch.load(SOURCE/'experiments/ssm/best.pt',map_location='cpu',weights_only=True)
    m=d.f500.make('ssm').cuda().eval()
    m.load_state_dict(w['model'])
    net=freeze_spatial_kernels(m)
    # The two old and two new head types consume only columns 50:53 of x.
    # Leave columns 0:50 at zero to make the unused inputs explicit.
    assert digest(SOURCE/'data/images96.npy')==IMAGE_SHA
    small=np.load(SOURCE/'data/images96.npy',mmap_mode='r')
    idx=d.va.numpy()
    n=len(idx)
    xy=torch.empty(n,2,device='cuda')
    prob=torch.empty(n,3,device='cuda')
    lookup=np.full(len(d.x),-1,dtype=int)
    lookup[idx]=np.arange(n)
    for start in 128*np.unique(idx//128):
        sl=slice(start,start+128)
        target=lookup[sl]
        sel=np.flatnonzero(target>=0)
        o=net(torch.from_numpy(np.array(small[sl])).cuda().float()/255.)
        xy[target[sel]]=o['center'][sel]
        prob[target[sel]]=o['quality'].softmax(-1)[sel]
    torch.testing.assert_close(xy.cpu(),d.x[d.va,48:50],rtol=0,atol=.002)
    torch.testing.assert_close(prob.cpu(),d.x[d.va,50:],rtol=0,atol=.0001)
    x=torch.zeros(n,53,device='cuda')
    x[:,50:]=((prob-d.mean[50:].cuda())/d.scale[50:].cuda()).clamp(-10,10)
    patch0=torch.empty(n,1024,device='cuda',dtype=torch.float16)
    patch1=torch.empty(n,574,device='cuda',dtype=torch.float16)
    user,eye,index,ts=(d.y[k][d.va].numpy() for k in ('user','eye','index','timestamp'))
    src=SOURCE.parent/'Eye_gaze_v0.9.499/data'
    seen=np.zeros(n,dtype=int)
    for u in VAL:
        for side in (0,1):
            stem=f'user{u}_eye{side}'
            pos=np.flatnonzero((user==u)&(eye==side))
            with np.load(src/'full_training'/(stem+'.npz')) as z:
                role=z['subject_role']
                ids=np.flatnonzero((role=='validation')&z.get('source_readable',np.ones(len(role),bool)))
                assert np.array_equal(ts[pos],z['timestamp_us'][ids])
                assert np.array_equal(index[pos],z['index'][ids])
            ims=np.load(src/'full_images'/(stem+'.npy'),mmap_mode='r')
            for start in range(0,len(ids),256):
                sl=slice(start,start+256)
                i=pos[sl]
                im=torch.from_numpy(ims[ids[sl]]).cuda()
                p=xy[i]
                patch0[i]=local32(im[:,None],p)
                f=features(im,p)
                r=boundary(im,p,f)
                patch1[i]=compress(second(im,p,f),torch.cat([f[:,:60],r],1))
                seen[i]+=1
    assert (seen==1).all()
    plan=load(ROOT/'plan.json')
    heads={'old6':[(ROOT.parent/'motion_runs','reflect4',MotionSpec,MotionLiquid),
                   (ROOT.parent/'symmetry_runs','plain_reflect4_fixed',SymSpec,SymLiquid)],
           'new6':[(ROOT,k,FusionSpec,Fusion) for k in plan['history']]}
    report={}
    for tag,group in heads.items():
        patches=patch0 if tag=='old6' else patch1
        pred=[]
        repeated=[]
        regular=[]
        for path,key,S,C in group:
            for seed in SEEDS:
                weight=torch.load(path/f'{key}_{seed}'/'best.pt',weights_only=True,map_location='cpu')
                s=S(**weight['spec'])
                assert not s.repeat
                assert torch.equal(weight['mean'],d.mean) and torch.equal(weight['scale'],d.scale)
                model=C(s).cuda().eval()
                model.load_state_dict(weight['model'])
                keys,gaps,mask=windows(user,eye,index,ts,s.length)
                center=[]
                current=[]
                fixed=[]
                for beg in range(0,n,512):
                    sl=slice(beg,beg+512)
                    i=keys[sl]
                    fx=torch.zeros(len(i),3,device='cuda',dtype=torch.long)
                    center.append(model(x[i],xy[i],gaps[sl],mask[sl],patches[i].float(),fx))
                    if tag=='new6':
                        j=i[:,-1:].expand_as(i)
                        current.append(model(x[j],xy[j],gaps[sl],mask[sl],patches[j].float(),fx))
                        fixed.append(model(x[i],xy[i],(gaps[sl]>0).float(),mask[sl],patches[i].float(),fx))
                pred.append(torch.cat(center).cpu())
                if current:
                    repeated.append(torch.cat(current).cpu())
                    regular.append(torch.cat(fixed).cpu())
        c=torch.stack(pred).mean(0)
        double,_=metrics(d,np.stack(pred).mean(0,dtype=np.float64))
        with np.load(ROOT/'paired_frames.npz') as z:
            delta=float(np.max(np.abs(c.numpy()-z[tag+'_center'])))
        assert delta<.0003,delta
        official=d.score(c,prob.cpu())
        report[tag]=dict(max_center_deviation_px=delta,all_deg=official['all_deg'],
                         fp64=double['all_deg'],high_deg=official['high_deg'])
        if repeated:
            for name,centers in [('same_weights_current',repeated),('same_weights_fixed_clock',regular)]:
                v=d.score(torch.stack(centers).mean(0),prob.cpu())
                report[tag][name]={k:v[k] for k in ('all_deg','high_deg','legacy_deg')}
        print(tag,report[tag],flush=True)
    save(ROOT/'raw_replay.json',dict(frames=n,test_opened=False,metrics=report))

if __name__=='__main__': run()

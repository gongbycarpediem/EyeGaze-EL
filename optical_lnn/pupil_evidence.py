"""Per-image, label-free measurements for an optical liquid network.

Each candidate is a dark-to-light transition along 64 radial lines.
The solver is an optical feature extractor, never a source of labels.
"""
import json
import math
import numpy as np
import torch
import torch.nn.functional as F
from optical_data import Data, SOURCE, TRAIN, VAL, HASHES, digest
from verify_six import ROOT, save
import run_optical_queue as policy

K = 6
N = 64
P = 10


@torch.no_grad()
def features(im,xy):
    """im [B,260,346] uint8 and *predicted* VisionSSM centers [B,2]."""
    opts=dict(device=xy.device,dtype=xy.dtype)
    theta=(torch.arange(N,**opts)+.5)*(2*math.pi/N)
    cs=torch.stack([theta.cos(),theta.sin()],-1)
    rad=torch.arange(0.5,44.,1.,**opts)
    points=xy[:,None,None,:]+cs[None,:,None,:]*rad[None,None,:,None]
    grid=(points+.5)*(2/xy.new_tensor([346,260]))-1
    v=F.grid_sample(im[:,None].float(),grid,align_corners=False,padding_mode='border')[:,0]
    lo=v[:,:,:10].flatten(1).median(-1).values.clamp(0,30)
    mid=v[:,:,26:36].flatten(1).median(-1).values
    span=(mid-lo).clamp(12,95)
    th=torch.stack([lo+span*a for a in (.23,.43,.63)]+[lo+a for a in (5.,12.,20.)],1)
    diff=th[:,:,None,None]-v[:,None,:,:]
    # Largest cumulative evidence for being inside a dark blob, with a bounded
    # contribution per pixel to allow brief specular highlights.
    score=(diff/6.).clamp(-1,1).cumsum(-1)
    idx=score.argmax(-1,keepdim=True).clamp_max(len(rad)-2)
    a=diff.gather(-1,idx).squeeze(-1)
    b=diff.gather(-1,idx+1).squeeze(-1)
    rr=idx.squeeze(-1).float()+.5+(a/(a-b).clamp_min(.01)).clamp(0,1)
    valid=(rr>4)&(rr<42)&(a>=0)&(b<=0)
    # Fit Ax² + 2Bxy + Cy² + 2Dx + 2Ey = 1 in scaled image coordinates.
    x,y=(rr[:,:,:,None]*cs[None,None,:,:]/20.).unbind(-1)
    M=torch.stack([x*x,2*x*y,y*y,2*x,2*y],dim=-1)
    w0=valid.float()*((a-b)/4).clamp(.35,1.)
    w=w0
    eye=torch.eye(5,**opts)*.0001
    prior=xy.new_tensor([1.,0.,1.,0.,0.])*.0001
    for temp in (.35,.16,.09,.055,.04):
        X=M*w[...,None]
        C=torch.linalg.solve_ex(X.transpose(-1,-2)@M+eye,X.sum(-2)+prior)[0]
        res=(M*C[:,:,None,:]).sum(-1)-1.
        w=w0/(1.+(res/temp)**2)
    a,b,c,d,e=C.unbind(-1)
    det=a*c-b*b
    cx=(b*e-c*d)/det.clamp_min(.001)
    cy=(b*d-a*e)/det.clamp_min(.001)
    scale=(1.-cx*d-cy*e)/det.clamp_min(.001)
    rx=(c*scale).clamp_min(0).sqrt()
    ry=(a*scale).clamp_min(0).sqrt()
    corr=-b/(a*c).clamp_min(.001).sqrt()
    good=(det>.02)&(a>0)&(c>0)&(rx<2.5)&(ry<2.5)&(cx.abs()<1.2)&(cy.abs()<1.2)
    good=good & ((res.abs().lt(.16)&valid).sum(-1)>=14)
    feat=torch.stack([cx*20,cy*20,rx,ry,corr,w.mean(-1),
                      ((res.abs()<.16)&valid).float().mean(-1),valid.float().mean(-1),
                      th/30.,good.float()],-1)
    feat=torch.where(good[:,:,None],feat,0.)
    profiles=torch.cat([rr/20.-1., ((v-lo[:,None,None])/span[:,None,None]).clamp(0,2).mean(-1)[:,None],
                        (v.amax(-1)/128.)[:,None]],1)
    return torch.cat([feat.flatten(1),profiles.flatten(1)],-1).half()


def prepare():
    ROOT.mkdir(exist_ok=True)
    policy.DEST=ROOT
    policy.check_pause()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    d=Data(SOURCE.resolve())
    old=SOURCE.parent/'Eye_gaze_v0.9.499/data'
    dest=ROOT/'evidence.npy'
    if (ROOT/'evidence.json').exists():
        raise FileExistsError('Evidence already prepared')
    arr=np.lib.format.open_memmap(dest,mode='w+',dtype=np.float16,
                                   shape=(len(d.x),K*P+(K+2)*N))
    seen=np.zeros(len(arr),int)
    counts=[]
    for u in TRAIN+VAL:
        for eye in [0,1]:
            policy.check_pause()
            name=f'user{u}_eye{eye}'
            pos=torch.where((d.y['user']==u)&(d.y['eye']==eye))[0].numpy()
            with np.load(old/'full_training'/(name+'.npz')) as z:
                role=z['subject_role']
                readable=z.get('source_readable',np.ones(len(role),bool))
                ids=np.flatnonzero((role==('train' if u in TRAIN else 'validation'))&readable)
                assert np.array_equal(d.y['timestamp'][pos],z['timestamp_us'][ids])
                assert np.array_equal(d.y['index'][pos],z['index'][ids])
                if u in VAL:
                    assert not np.any(z['calibration_fit_window'][ids])
                counts.append(dict(user=u,eye=eye,n=len(pos),raw=len(role),cal=int((role=='cal').sum()),
                     guard=int((role=='guard').sum()),unreadable=int((~readable).sum()),
                     quality_valid=int(z['quality_valid'][ids].sum()),
                     ready=int(z['prediction_ready'][ids].sum())))
            ims=np.load(old/'full_images'/(name+'.npy'),mmap_mode='r')
            for j in range(0,len(ids),256):
                sl=slice(j,j+256)
                hi=torch.from_numpy(ims[ids[sl]]).cuda()
                center=d.x[pos[sl],48:50].cuda()
                feats=features(hi,center).cpu().numpy()
                assert np.isfinite(feats).all()
                arr[pos[sl]]=feats
                seen[pos[sl]]+=1
            print(name,len(ids),flush=True)
    assert (seen==1).all()
    arr.flush()
    save(ROOT/'evidence.json',dict(code=digest(__file__),cache=digest(dest),
        keys=HASHES['data/targets.npz'],train=TRAIN,val=VAL,streams=counts,test_opened=False))


if __name__=='__main__':
    prepare()

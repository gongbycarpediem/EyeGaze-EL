"""Liquid center refinement using optical evidence along an estimated ellipse."""
from dataclasses import dataclass,replace,asdict
import argparse
import json
import math
import msvcrt
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from refine_lnn import (RefSpec,Refine,RefStep,setup,ROOT,policy,get_spec,engine,
                        digest,SEEDS,window_check)
from pupil_evidence import SOURCE,Data,TRAIN,VAL,K,P,N,save
from second_look import consensus


@torch.no_grad()
def boundary(im,xy,orig):
    """Eight intensity bands around an estimated rim, in sensor pixels."""
    g=orig[:,:K*P].float().unflatten(-1,(K,P))
    w=(g[:,:,5]*4.+g[:,:,6]*4.-20.*(1-g[:,:,9])).softmax(-1)
    anchor=xy+consensus(orig)
    angle=(torch.arange(2*N,device=xy.device)+.5)*(math.pi/N)
    v=torch.stack([angle.cos(),angle.sin()],-1)
    xn,yn=(v[None,None,:,:]/g[:,:,None,2:4].clamp_min(.2)).unbind(-1)
    corr=g[:,:,4,None].clamp(-.96,.96)
    r=20.*((1.-corr*corr)/(xn*xn+yn*yn-2*corr*xn*yn).clamp_min(.01)).sqrt()
    r=(w[:,:,None]*r).sum(1).clamp(6,36)
    t=xy.new_tensor([-7.,-4.,-2.,-1.,0.,1.,2.,4.,7.,11.])
    rad=(r[:,:,None]+t).clamp_min(0.)
    pts=anchor[:,None,None,:]+rad[:,:,:,None]*v[None,:,None,:]
    grid=(pts+.5)*(2./xy.new_tensor([346.,260.]))-1.
    a=F.grid_sample(im[:,None].float(),grid,align_corners=False,padding_mode='border')[:,0]
    lo=a[:,:,:2].flatten(1).median(1).values
    hi=a[:,:,-2:].flatten(1).median(1).values
    raw=((a-lo[:,None,None])/(hi-lo).clamp_min(12.)[:,None,None])
    sig=raw.clamp(-.25,1.65)
    feat=torch.stack([sig[:,:,:2].mean(-1),sig[:,:,2],sig[:,:,3],
                     sig[:,:,4],sig[:,:,5],sig[:,:,6],sig[:,:,7:].mean(-1),
                     (raw.amax(-1)-1).clamp(0,4)*.5],1)
    return feat.unflatten(-1,(N,2)).mean(-1).flatten(1).half()


def prepare():
    policy.DEST=ROOT
    policy.check_pause()
    torch.set_num_threads(2)
    d=Data(SOURCE.resolve())
    old=SOURCE.parent/'Eye_gaze_v0.9.499/data'
    dest=ROOT/'rim.npy'
    if (ROOT/'rim.json').exists(): raise FileExistsError(dest)
    meta=json.loads((ROOT/'evidence.json').read_text())
    assert digest(ROOT/'evidence.npy')==meta['cache']
    src=np.load(ROOT/'evidence.npy',mmap_mode='r')
    arr=np.lib.format.open_memmap(dest,mode='w+',dtype=np.float16,shape=(len(src),8*N))
    seen=np.zeros(len(d.x),int)
    for u in TRAIN+VAL:
        for eye in (0,1):
            policy.check_pause()
            name=f'user{u}_eye{eye}'
            pos=torch.where((d.y['user']==u)&(d.y['eye']==eye))[0].numpy()
            with np.load(old/'full_training'/(name+'.npz')) as z:
                role=z['subject_role']
                readable=z.get('source_readable',np.ones(len(role),bool))
                ids=np.flatnonzero((role==('train' if u in TRAIN else 'validation'))&readable)
                assert np.array_equal(d.y['timestamp'][pos],z['timestamp_us'][ids])
                assert np.array_equal(d.y['index'][pos],z['index'][ids])
            ims=np.load(old/'full_images'/(name+'.npy'),mmap_mode='r')
            for j in range(0,len(ids),256):
                sl=slice(j,j+256)
                idx=pos[sl]
                hi=torch.from_numpy(ims[ids[sl]]).cuda()
                orig=torch.from_numpy(src[idx]).cuda()
                f=boundary(hi,d.x[idx,48:50].cuda(),orig).cpu().numpy()
                assert np.isfinite(f).all()
                arr[idx]=f
                seen[idx]+=1
    assert (seen==1).all()
    arr.flush()
    save(ROOT/'rim.json',dict(code=digest(__file__),cache=digest(dest),parent=meta['cache'],test_opened=False))


@dataclass(frozen=True)
class RimSpec(RefSpec):
    rim_hash:str=''
    refine:str=''
    centered:bool=False
    dual:bool=False


class Dual(nn.Module):
    """Instantaneous drive plus liquid state. All gates use only causal inputs."""
    def __init__(self,slow,h):
        super().__init__()
        self.slow=slow
        self.fast=nn.Linear(h,4*h)
        self.gain=nn.Parameter(torch.ones(4*h)*.3)
    def forward(self,both):
        z,h=both.chunk(2,dim=-1)
        return self.slow(both)+self.gain*self.fast(z)


class Rim(Refine):
    def __init__(self,spec):
        super().__init__(spec)
        if spec.dual:
            self.cell=Dual(self.cell,spec.width)
    def forward(self,x,xy,dt,active,patch,effects):
        if self.spec.centered:
            b=patch[:,:,K*P:].unflatten(-1,(8,N))
            patch=torch.cat([patch[:,:,:K*P],(b-b.mean(-1,keepdim=True)).flatten(-2)],-1)
        return super().forward(x,xy,dt,active,patch,effects)


def rim_spec(name,base):
    tokens=name.split('_')
    opts=[k for k in tokens if k not in ('rim','centered','dual')]
    s=get_spec('_'.join(opts) if opts else 'bias',base)
    m=json.loads((ROOT/'rim.json').read_text())
    assert not s.shifted and m['parent']==base.cache_hash
    return RimSpec(**asdict(replace(s,driver_hash=digest(__file__))),rim_hash=m['cache'],
                   refine=s.driver_hash,centered='centered' in tokens,dual='dual' in tokens)


def rim_cache(store):
    m=json.loads((ROOT/'rim.json').read_text())
    assert not m['test_opened'] and digest(ROOT/'rim.npy')==m['cache'] and m['code']==digest(__file__)
    return torch.cat([store[:,:K*P],torch.from_numpy(np.load(ROOT/'rim.npy')).cuda()],1)


def run(names,seeds):
    policy.DEST=ROOT
    clock=0.
    def poll():
        nonlocal clock
        if time.monotonic()-clock>1:
            policy.check_pause()
            clock=time.monotonic()
    poll()
    gpu,store,base=setup(poll)
    gpu.patch=rim_cache(store)
    engine.Liquid=Rim
    engine.Step=RefStep
    for name in names:
        spec=rim_spec(name,base)
        window_check(gpu,spec.length)
        for seed in seeds:
            result=engine.fit(gpu,ROOT/f'{name}_{seed}',spec,seed,poll,lambda **kw:None)
            assert not gpu.effects[gpu.d.va.cuda()].any()
            print('FINISHED',name,seed,result['selected']['all_deg'],flush=True)
            torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='*')
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    a=p.parse_args()
    with (ROOT/'rim.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if a.prepare: prepare()
        if a.names: run(a.names,a.seeds)

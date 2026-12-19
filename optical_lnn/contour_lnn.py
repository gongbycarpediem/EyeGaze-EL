"""Closed-form liquid cells over current and past optical contour evidence."""
import argparse
from dataclasses import dataclass,replace
import json
import msvcrt
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from pupil_evidence import ROOT,K,P,N,policy,digest,save,Data,SOURCE,HASHES
from verify_six import window_check,SEEDS
from explore_robust import Pool
import fit_liquid as engine


@dataclass(frozen=True)
class Config:
    length:int=4
    width:int=64
    repeat:bool=False
    local:bool=True
    fixed:bool=False
    adaptive:bool=True
    profiles:bool=False
    mix:bool=True
    relative:bool=False
    swap:bool=False
    driver_hash:str=''
    cache_hash:str=''
    feature_hash:str=''


def orient():
    # Reflections followed optionally by transposition. qnew = A qold.
    a=[]
    lookup=[]
    theta=(torch.arange(N)+.5)*2*torch.pi/N
    v=torch.stack([theta.cos(),theta.sin()],-1)
    for k in range(8):
        mat=torch.diag(torch.tensor([(-1.)**(k&1),(-1.)**((k>>1)&1)]))
        if k&4: mat=mat.flip(0)
        idx=(v@mat@v.T).argmax(1)
        assert torch.unique(idx).numel()==N
        a.append(mat)
        lookup.append(idx)
    return torch.stack(a),torch.stack(lookup)


class Contour(nn.Module):
    def __init__(self,spec):
        super().__init__()
        self.spec=spec
        h=spec.width
        A,lookup=orient()
        self.register_buffer('A',A)
        self.register_buffer('lookup',lookup)
        if spec.profiles:
            self.optical=nn.Sequential(nn.Linear((K+2)*N,48),nn.SiLU())
        self.project=nn.Sequential(nn.Linear(K*P+6+48*spec.profiles,h),nn.SiLU())
        self.cell=nn.Sequential(nn.Linear(2*h,h),nn.Tanh(),nn.Linear(h,4*h))
        if spec.adaptive:
            self.rate=nn.Linear(2*h,h)
            nn.init.zeros_(self.rate.weight)
            with torch.no_grad():
                self.rate.bias.copy_(torch.linspace(-1.5,2.5,h))
        self.readout=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,2+K*spec.mix))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self,x,xy,dt,active,patch,effects):
        B,T=x.shape[:2]
        code=effects[:,2]
        A=self.A[code]
        sign=A.sum(-1)
        swap=(code>=4)[:,None,None,None]
        geom=patch[:,:,:K*P].reshape(B,T,K,P)
        offsets=geom[:,:,:,:2]
        radii=geom[:,:,:,2:4]
        weight=4.*geom[:,:,:,5]+4.*geom[:,:,:,6]-20.*(1.-geom[:,:,:,9])
        prior=(weight.softmax(-1)[...,None]*offsets).sum(-2) if self.spec.relative else 0.
        if self.spec.relative:
            offsets=(offsets-prior[:,:,None])*geom[:,:,:,9:10]
        anchor=xy+prior
        offsets=torch.where(swap,offsets.flip(-1),offsets)*sign[:,None,None,:]
        radii=torch.where(swap,radii.flip(-1),radii)
        corr=geom[:,:,:,4:5]*sign.prod(-1)[:,None,None,None]
        basic=torch.cat([(offsets/2).asinh(),radii,corr,geom[:,:,:,5:]],-1).flatten(2)
        gap=dt.unsqueeze(-1)
        if self.spec.fixed: gap=(gap>0).float()
        delta=torch.diff(anchor,dim=1,prepend=anchor[:,:1])
        delta=torch.bmm(delta,A.transpose(1,2))
        motion=torch.where(gap>0,(delta/4).asinh(),0.)
        parts=[basic,x[:,:,50:],motion,gap]
        if self.spec.profiles:
            rays=patch[:,:,K*P:].reshape(B,T,K+2,N)
            rays=rays.gather(-1,self.lookup[code][:,None,None,:].expand(-1,T,K+2,-1))
            parts.append(self.optical(rays.flatten(2)))
        z=self.project(torch.cat(parts,-1))
        h=torch.zeros_like(z[:,0])
        for t in range(T):
            both=torch.cat([z[:,t],h],-1)
            u,v,a,b=self.cell(both).chunk(4,-1)
            update=torch.lerp(u.tanh(),v.tanh(),torch.sigmoid(a*gap[:,t]+b))
            if self.spec.adaptive:
                carry=torch.where(gap[:,t]>0,torch.exp(-gap[:,t]*F.softplus(self.rate(both))),0.)
                update=torch.lerp(update,h,carry)
            h=torch.where(active[:,t,None],update,h)
        head=self.readout(h)
        out=16.*(head[:,:2]/4.).tanh()
        if self.spec.mix:
            w=(weight[:,-1]+head[:,2:]).softmax(-1)
            out=out+(w[:,:,None]*offsets[:,-1]).sum(1)
        return anchor[:,-1]+torch.bmm(out[:,None],A).squeeze(1)


GraphStep=engine.Step
class AugStep(GraphStep):
    def __init__(self,model,gpu):
        self.gpu=gpu
        self.spec=model.spec
        gpu.effects.zero_()
        super().__init__(model,gpu)

    def epoch(self,opt,order,poll):
        self.gpu.effects[self.gpu.train,2]=torch.randint(0,8 if self.spec.swap else 4,
                                                        (len(order),),device='cuda')
        return super().epoch(opt,order,poll)


def setup(poll):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    d=Data(SOURCE.resolve())
    gpu=Pool(d,SOURCE,poll)
    info=json.loads((ROOT/'evidence.json').read_text())
    assert not info['test_opened'] and info['keys']==HASHES['data/targets.npz']
    assert digest(engine.HERE/'pupil_evidence.py')==info['code']
    assert digest(ROOT/'evidence.npy')==info['cache']
    store=torch.from_numpy(np.load(ROOT/'evidence.npy')).cuda()
    gpu.effects=torch.zeros(len(d.x),3,dtype=torch.long,device='cuda')
    return gpu,store,Config(driver_hash=digest(__file__),cache_hash=info['cache'],feature_hash=info['code'])


def config(name,base):
    tokens=name.split('_')
    params=dict(rays=dict(profiles=True),fits={},relative=dict(relative=True),
                direct=dict(mix=False),plain=dict(adaptive=False,fixed=True),swap=dict(swap=True),
                repeat=dict(repeat=True),fixed=dict(fixed=True),long=dict(length=8),
                short=dict(length=2),wide=dict(width=96))
    for k in tokens:
        base=replace(base,**params[k])
    return base


def run(names,seeds):
    policy.DEST=ROOT
    clock=0.
    def poll():
        nonlocal clock
        if time.monotonic()-clock>1.:
            policy.check_pause()
            clock=time.monotonic()
    poll()
    gpu,store,base=setup(poll)
    engine.Liquid=Contour
    engine.Step=AugStep
    for name in names:
        spec=config(name,base)
        gpu.patch=store if spec.profiles else store[:,:K*P].contiguous()
        window_check(gpu,spec.length)
        for seed in seeds:
            poll()
            key=f'{name}_{seed}'
            result=engine.fit(gpu,ROOT/key,spec,seed,poll,lambda **kw:None)
            assert not gpu.effects[gpu.d.va.cuda()].any()
            print('FINISHED',key,result['selected']['all_deg'],flush=True)
            torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+')
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    args=p.parse_args()
    with (ROOT/'fit.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        run(args.names,args.seeds)

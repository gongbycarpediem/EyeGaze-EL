"""Rapid observation and slow liquid state driven by two optical scales."""
import argparse
from dataclasses import dataclass,asdict,replace
import json
import msvcrt
import time
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from rim_lnn import (rim_cache,rim_spec,RimSpec,RefStep,setup,engine,policy,digest,
                     ROOT,window_check,SEEDS,K,P,N)
from refine_lnn import load_shift
from contour_lnn import orient


@dataclass(frozen=True)
class FusionSpec(RimSpec):
    rim_code:str=''
    law:str='cfc'
    centered:bool=True


def fusion_spec(name,base):
    tokens=name.split('_')
    law=next((i for i in tokens if i in ('exp','two')),'cfc')
    mode='_'.join(t for t in tokens if t not in ('join','raw',law))
    r=rim_spec(mode or 'rim',base)
    m=json.loads((ROOT/'recentered.json').read_text())
    assert m['parent']==r.cache_hash
    s=replace(r,shifted=True,centered='raw' not in tokens,driver_hash=digest(__file__),shifted_hash=m['cache'])
    return FusionSpec(**asdict(s),rim_code=r.driver_hash,law=law)


def compress(shift,rim):
    # Average adjacent directions before the learned projection. Two streams:
    # centered radii and intensities sampled close to the estimated boundary.
    def pack(a):
        return a.float().reshape(len(a),8,N//2,2).mean(-1).flatten(1).half()
    return torch.cat([shift[:,:K*P],pack(shift[:,K*P:-2]),pack(rim[:,K*P:]),shift[:,-2:]],1)


def joined(store):
    return compress(load_shift(),rim_cache(store))


class Fusion(nn.Module):
    def __init__(self,spec):
        super().__init__()
        self.spec=spec
        h=spec.width
        mat,idx=orient()
        assert torch.equal(idx[:,::2]//2,idx[:,1::2]//2)
        self.register_buffer('mat',mat)
        self.register_buffer('index',idx[:,::2]//2)
        self.project=nn.Sequential(nn.Linear(8*N+K*P+6,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU())
        self.law=spec.law
        self.cell=nn.Sequential(nn.Linear(2*h,h),nn.Tanh(),nn.Linear(h,h*(4 if self.law=='cfc' else 2)))
        self.decay=nn.Parameter(torch.linspace(-1.,2.5,h))
        if self.law=='cfc':
            self.rate=nn.Linear(2*h,h,bias=False)
            nn.init.zeros_(self.rate.weight)
        if self.law=='two':
            self.fast=nn.Linear(h,h)
            self.output_gate=nn.Linear(2*h,h)
        self.head=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,2+K))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.bias=nn.Parameter(torch.zeros(2))

    def forward(self,x,xy,dt,active,patch,effects):
        B,T=x.shape[:2]
        code=effects[:,2]
        mat=self.mat[code]
        sign=mat.sum(-1)
        flip=(code>=4)[:,None,None,None]
        g=patch[:,:,:K*P].reshape(B,T,K,P)
        confidence=4.*g[...,5]+4.*g[...,6]-20.*(1.-g[...,9])
        offset=g[...,:2]
        pred=(confidence.softmax(-1)[...,None]*offset).sum(-2)
        anchor=xy+patch[:,:,-2:]+pred
        diff=(offset-pred[:,:,None])*g[...,9:10]
        diff=torch.where(flip,diff.flip(-1),diff)*sign[:,None,None]
        size=torch.where(flip,g[...,2:4].flip(-1),g[...,2:4])
        rho=g[...,4:5]*sign.prod(-1)[:,None,None,None]
        geo=torch.cat([(diff/2.).asinh(),size,rho,g[...,5:]],-1).flatten(2)
        lines=patch[:,:,K*P:-2].reshape(B,T,16,N//2)
        lines=lines.gather(-1,self.index[code][:,None,None].expand(-1,T,16,-1))
        if self.spec.centered: lines=lines-lines.mean(-1,keepdim=True)
        quality=x[:,:,50:] if not self.spec.clean else torch.zeros_like(x[:,:,50:])
        gap=dt.unsqueeze(-1)
        if self.spec.fixed: gap=(gap>0).float()
        move=torch.bmm(torch.diff(anchor,dim=1,prepend=anchor[:,:1]),mat.transpose(1,2))
        z=self.project(torch.cat([geo,lines.flatten(2),quality,(move/4.).asinh(),gap],-1))
        h=torch.zeros_like(z[:,0])
        for t in range(T):
            a=torch.cat([z[:,t],h],-1)
            if self.law=='cfc':
                p,q,s,b=self.cell(a).chunk(4,-1)
                goal=torch.lerp(p.tanh(),q.tanh(),(s*gap[:,t]+b).sigmoid())
                alpha=self.rate(a)
            else:
                drive,alpha=self.cell(a).chunk(2,-1)
                goal=drive.tanh()
            # Closed-form relaxation for frozen forcing/rate over this interval.
            tau_inv=F.softplus(alpha+self.decay)
            retain=torch.where(gap[:,t]>0,(-gap[:,t]*tau_inv).exp(),0.)
            h=torch.where(active[:,t,None],torch.lerp(goal,h,retain),h)
        if self.law=='two':
            gate=self.output_gate(torch.cat([z[:,-1],h],-1)).sigmoid()
            h=torch.lerp(h,self.fast(z[:,-1]).tanh(),gate)
        out=self.head(h)
        w=(confidence[:,-1]+out[:,2:]).softmax(-1)
        delta=16.*(out[:,:2]/4.).tanh()+(w[:,:,None]*diff[:,-1]).sum(1)
        return anchor[:,-1]+torch.bmm(delta[:,None],mat).squeeze(1)+2*self.bias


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
    gpu.patch=joined(store)
    engine.Liquid=Fusion
    engine.Step=RefStep
    for name in names:
        spec=fusion_spec(name,base)
        window_check(gpu,spec.length)
        for seed in seeds:
            result=engine.fit(gpu,ROOT/f'{name}_{seed}',spec,seed,poll,lambda **kw:None)
            assert not gpu.effects[gpu.d.va.cuda()].any()
            print('FINISHED',name,seed,result['selected']['all_deg'],flush=True)
            torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+')
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    args=p.parse_args()
    with (ROOT/'fusion.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        run(args.names,args.seeds)

"""Test orientation augmentation, camera bias and innovations in the liquid state."""
import argparse
import json
import time
import msvcrt
from dataclasses import dataclass,replace,asdict
import numpy as np
import torch
from torch import nn
from contour_lnn import (Contour, Config, AugStep, GraphStep, setup, config, engine,
                         ROOT, policy, digest, SEEDS, window_check, K, P)


@dataclass(frozen=True)
class RefSpec(Config):
    orientation:int=4
    sensor:bool=True
    innovation:bool=False
    shifted:bool=False
    clean:bool=False
    parent:str=''
    shifted_hash:str=''


class Innovation(nn.Module):
    """An innovation in the current input changes the drive to the CfC."""
    def __init__(self,base,width):
        super().__init__()
        self.base=base
        self.fast=nn.Linear(width,width,bias=False)
        self.gate=nn.Linear(2*width,width)
        nn.init.zeros_(self.fast.weight)

    def forward(self,x):
        z=self.base(x)
        diff=torch.diff(z,dim=1,prepend=z[:,:1])
        return z+self.fast(diff)*self.gate(torch.cat((z,diff.abs()),-1)).sigmoid()


class Refine(Contour):
    def __init__(self,spec):
        super().__init__(spec)
        if spec.sensor:
            self.bias=nn.Parameter(torch.zeros(2))
        if spec.innovation:
            self.project=Innovation(self.project,spec.width)

    def forward(self,x,xy,dt,active,patch,effects):
        if self.spec.shifted:
            xy=xy+patch[:,:,-2:]
            patch=patch[:,:,:-2]
        if self.spec.clean:
            x=torch.zeros_like(x)
        out=super().forward(x,xy,dt,active,patch,effects)
        if self.spec.sensor:
            out=out+2*self.bias
        return out


class RefStep(AugStep):
    def epoch(self,opt,order,poll):
        code=torch.randint(0,self.spec.orientation,(len(order),),device='cuda')
        self.gpu.effects[self.gpu.train,2]=code
        return GraphStep.epoch(self,opt,order,poll)


def get_spec(name,base):
    b=RefSpec(**asdict(config('rays_relative',base)),parent=base.driver_hash)
    b=replace(b,driver_hash=digest(__file__))
    modes=dict(bias={},natural=dict(orientation=1),horizontal=dict(orientation=2),
               full=dict(orientation=8,swap=True),innovation=dict(innovation=True),
               clean=dict(clean=True),shift=dict(shifted=True),small=dict(width=32))
    for k in name.split('_'):
        b=replace(b,**modes[k]) if k in modes else config(k,b)
    if b.shifted:
        m=json.loads((ROOT/'recentered.json').read_text())
        b=replace(b,shifted_hash=m['cache'])
    return b


def load_shift():
    m=json.loads((ROOT/'recentered.json').read_text())
    assert not m['test_opened'] and m['code']==digest(engine.HERE/'second_look.py')
    assert digest(ROOT/'recentered.npy')==m['cache']
    return torch.from_numpy(np.load(ROOT/'recentered.npy')).cuda()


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
    shifted=None
    engine.Liquid=Refine
    engine.Step=RefStep
    for name in names:
        spec=get_spec(name,base)
        if spec.shifted and shifted is None: shifted=load_shift()
        gpu.patch=shifted if spec.shifted else store
        window_check(gpu,spec.length)
        for seed in seeds:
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
    with (ROOT/'refine.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        run(args.names,args.seeds)

"""Cached two-step visibility dynamics, independent of eye-motion experts."""
import torch
from torch import nn


def encode_views(gate,x):
    n=len(x);x=x.reshape(n*2,1,32,48)
    mean=x.mean((2,3));std=x.std((2,3),unbiased=False).clamp_min(1/255)
    z=gate.net(((x-mean[:,:,None,None])/std[:,:,None,None]).clamp(-5,5))
    return torch.cat([z.mean((2,3)),z.amax((2,3)),mean,std],1).reshape(n,68)


class VisibilityHead(nn.Module):
    def __init__(self,temporal=True):
        super().__init__();self.temporal=temporal
        self.base=nn.Linear(68,4)
        self.change=nn.Sequential(nn.LayerNorm(206),nn.Linear(206,32),nn.SiLU(),nn.Linear(32,5))
        nn.init.zeros_(self.change[-1].weight);nn.init.zeros_(self.change[-1].bias)

    def warm_start(self,gate_state):
        self.base.load_state_dict({'weight':gate_state['head.weight'],'bias':gate_state['head.bias']})

    def forward(self,features,previous,older,dt1,dt2):
        if self.temporal:
            # Normalize changes to 40 ms; masks reset only at real data boundaries.
            a=(features-previous)*(.04/dt1.clamp_min(.001)).clamp(.25,4)[:,None]*(dt1>0)[:,None]
            b=(previous-older)*(.04/dt2.clamp_min(.001)).clamp(.25,4)[:,None]*(dt2>0)[:,None]
            times=torch.stack([dt1,dt2],1)/.04
        else:
            a=torch.zeros_like(features);b=torch.zeros_like(features);times=features.new_zeros(len(features),2)
        delta=self.change(torch.cat([features,a,b,times],1))
        o=self.base(features)+delta[:,:4]
        return o[:,:3],o[:,3].sigmoid(),delta[:,4].tanh()


def batch_inputs(d,ids):
    return d['features'][ids],d['features'][d['prev1'][ids]],d['features'][d['prev2'][ids]],d['dt1'][ids],d['dt2'][ids]

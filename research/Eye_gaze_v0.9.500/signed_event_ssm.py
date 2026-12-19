import torch
from torch import nn
from torch.nn import functional as F
from local_event_ssm import LocalEventSSM

class SignedEventSSM(LocalEventSSM):
    def __init__(self,use_position=True,global_quality=False,spatial_quality=False):
        super().__init__();self.contour=nn.Linear(16,1)
        self.use_position=use_position
        if not use_position:del self.pos
        self.global_quality=nn.Linear(32,3,bias=False) if global_quality else None
        if self.global_quality is not None:nn.init.zeros_(self.global_quality.weight)
        self.spatial_quality=nn.Linear(32,3,bias=False) if spatial_quality else None
        if self.spatial_quality is not None:nn.init.zeros_(self.spatial_quality.weight)
    @staticmethod
    def spatial_moments(h):
        y=torch.linspace(-1,1,h.shape[1],device=h.device,dtype=h.dtype)[None,:,None,None]
        x=torch.linspace(-1,1,h.shape[2],device=h.device,dtype=h.dtype)[None,None,:,None]
        return torch.cat(((h*y).mean((1,2)),(h*x).mean((1,2))),dim=-1)
    def forward(self,x):
        h=self.input(x.float())
        if self.use_position:h=h+self.pos
        for block in self.blocks:h=block(h)
        result=self.out(h);result['pupil_mask']=self.contour(h).squeeze(-1)
        if self.global_quality is not None:
            # Quality needs eye-wide context even when no pupil can be localized.
            mean=h.mean((1,2));std=(h.var((1,2),unbiased=False)+1e-6).sqrt()
            result['quality']=result['quality']+self.global_quality(torch.cat((mean,std),dim=-1))
        if self.spatial_quality is not None:
            result['quality']=result['quality']+self.spatial_quality(self.spatial_moments(h))
        return result

def ellipse_loss(logits,geometry,quality):
    good=(quality==0)&torch.isfinite(geometry).all(1)&(geometry[:,2:4]>0).all(1)
    if not good.any():return logits.sum()*0
    y,x=torch.meshgrid(torch.arange(32,device=logits.device),torch.arange(48,device=logits.device),indexing='ij')
    g=geometry[good];dx=(x+.5)/48*346-.5-g[:,0,None,None];dy=(y+.5)/32*260-.5-g[:,1,None,None]
    co=g[:,4,None,None].cos();si=g[:,4,None,None].sin()
    r=((dx*co+dy*si)/g[:,2,None,None]).square()+((-dx*si+dy*co)/g[:,3,None,None]).square()
    target=(r<=1).float();v=logits[good]
    # Equal inside/outside contributions prevent a background-only shortcut.
    pos=(F.softplus(-v)*target).sum((1,2))/target.sum((1,2)).clamp_min(1)
    neg=(F.softplus(v)*(1-target)).sum((1,2))/(1-target).sum((1,2)).clamp_min(1)
    return ((pos+neg)*.5).mean()

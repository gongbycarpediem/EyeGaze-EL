"""Read the same fine event states with spatial SSM at their native64x96 grid."""
import torch
from torch import nn
from torch.nn import functional as F
from fine_signed_model import make_model as base_model

def unpack(x):
    b=x.shape[0]
    return x.reshape(b,32,48,2,2,5).permute(0,1,3,2,4,5).reshape(b,64,96,5)

class FineSpatial(nn.Module):
    def __init__(self):
        super().__init__();self.base=base_model();m=self.base
        inp=nn.Linear(5,16);pixel=nn.Linear(16,1)
        with torch.no_grad():
            inp.weight.copy_(m.input.weight[:,:5]*4);inp.bias.copy_(m.input.bias)
            pixel.weight.copy_(m.out.pixel.weight.mean(0,keepdim=True));pixel.bias.copy_(m.out.pixel.bias.mean().reshape(1))
        m.input=inp;m.out.pixel=pixel;m.out.patch_size=1
    def forward(self,x):return self.base(unpack(x))

def ellipse_loss(logits,geometry,quality):
    good=(quality==0)&torch.isfinite(geometry).all(1)&(geometry[:,2:4]>0).all(1)
    if not good.any():return logits.sum()*0
    height,width=logits.shape[-2:]
    y,x=torch.meshgrid(torch.arange(height,device=logits.device),torch.arange(width,device=logits.device),indexing='ij')
    g=geometry[good];dx=(x+.5)/width*346-.5-g[:,0,None,None];dy=(y+.5)/height*260-.5-g[:,1,None,None]
    co=g[:,4,None,None].cos();si=g[:,4,None,None].sin()
    r=((dx*co+dy*si)/g[:,2,None,None]).square()+((-dx*si+dy*co)/g[:,3,None,None]).square()
    target=(r<=1).float();v=logits[good]
    pos=(F.softplus(-v)*target).sum((1,2))/target.sum((1,2)).clamp_min(1)
    neg=(F.softplus(v)*(1-target)).sum((1,2))/(1-target).sum((1,2)).clamp_min(1)
    return ((pos+neg)*.5).mean()

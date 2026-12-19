"""A liquid readout in gaze space. No target or identity is accepted by features."""
from dataclasses import dataclass
import argparse, msvcrt
import torch
from torch import nn
import torch.nn.functional as F
from screen_train import OUT,SEEDS,load_screen,fit,poller,digest
from second_look import consensus


@torch.no_grad()
def describe(xy,optical,b,mapped):
    p=optical.float()
    anchor=xy+p[:,-2:]+consensus(p)
    r=mapped(anchor,b)
    quad=mapped(anchor,{**b,'sphere_valid':torch.zeros_like(b['sphere_valid'])})
    q=(anchor-b['sphere_offset'])*b['sphere_inverse_scale']
    flag=b['sphere_valid'][:,None].float()
    normal=b['sphere_sign']*b['sphere_rotation'][:,2,:]
    # Estimate how close the optical center is to the spherical map's horizon.
    slack=(1-q.square().sum(-1,keepdim=True)).clamp(-1,1)*flag
    g=p[:,:60].reshape(-1,6,10)
    w=(4*g[...,5]+4*g[...,6]-20*(1-g[...,9])).softmax(-1)
    av=(g*w[:,:,None]).sum(1)
    a,c=av[:,2:3],av[:,3:4]
    feats=torch.cat([r, ((quad-r)*5).asinh(),normal*flag,slack,flag,
        (a-c)/(a+c+.001),av[:,4:5],av[:,5:7]],dim=-1)
    return feats


@torch.no_grad()
def prepare(gpu):
    d=gpu.d
    # Only frozen calibration fields. Not geometry, nominal, timestamps or labels.
    pieces=[]
    for ids in torch.arange(len(d.x)).split(4096):
        b={k:d.y[k][ids].cuda() for k in d.f500.CAL_KEYS}
        pieces.append(describe(gpu.center[ids],gpu.patch[ids],b,d.f500.mixed_ray))
    data=torch.cat(pieces)
    assert data.shape==(len(d.x),15) and data.isfinite().all()
    return data


@dataclass(frozen=True)
class RaySpec:
    both:bool
    length:int=4
    width:int=32
    local:bool=True
    repeat:bool=False
    orientation:int=2


class LiquidRay(nn.Module):
    def __init__(self,spec):
        super().__init__()
        self.spec=spec
        h=spec.width
        self.register_buffer('parity',torch.tensor([-1.,1,1,-1,1,1,-1,1,1,1,1,1,-1,1,1]))
        mask=torch.ones(15)
        if not spec.both: mask[3:6]=0
        self.register_buffer('mask',mask)
        self.project=nn.Sequential(nn.Linear(22,h),nn.SiLU())
        self.cell=nn.Sequential(nn.Linear(2*h,h),nn.Tanh(),nn.Linear(h,4*h))
        self.rate=nn.Linear(h*2,h)
        nn.init.zeros_(self.rate.weight)
        with torch.no_grad():self.rate.bias.copy_(torch.linspace(-1.,2.,h))
        self.read=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,3))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self,x,xy,dt,active,patch,effects):
        flip=torch.where(effects[:,2:3]>0,self.parity,1.)
        p=patch*flip[:,None,:]*self.mask
        vel=torch.diff(p[:,:,:3],dim=1,prepend=p[:,:1,:3])
        gap=dt.unsqueeze(-1)
        z=self.project(torch.cat([p,(10*vel).asinh(),x[:,:,50:].clamp(-3.,3.),gap],-1))
        h=torch.zeros_like(z[:,0])
        for i in range(z.size(1)):
            f=torch.cat([z[:,i],h],-1)
            a,b,c,e=self.cell(f).chunk(4,-1)
            target=torch.lerp(a.tanh(),b.tanh(),(c*gap[:,i]+e).sigmoid())
            keep=torch.where(gap[:,i]>0,(-gap[:,i]*F.softplus(self.rate(f))).exp(),0.)
            h=torch.where(active[:,i,None],torch.lerp(target,h,keep),h)
        residual=.5*torch.tanh(self.read(h))
        return F.normalize((p[:,-1,:3]+residual)*flip[:,:3],dim=-1)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--modes',nargs='+',default=['screen'])
    p.add_argument('--arms',nargs='+',default=['ray','ray_both'])
    args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    with (OUT/'ray.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        poll=poller()
        gpu,base,meta=load_screen(poll)
        gpu.patch=prepare(gpu)
        for mode in args.modes:
            for seed in args.seeds:
                for arm in args.arms:
                    assert arm in ('ray','ray_both','ray_repeat','ray_both_repeat')
                    spec=RaySpec(both='both' in arm,repeat=arm.endswith('repeat'))
                    fit(gpu,arm,spec,LiquidRay,seed,mode,poll,
                        extra=dict(ray_code=digest(__file__),cache=base.cache_hash))

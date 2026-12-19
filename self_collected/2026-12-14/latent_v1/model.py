"""Event-only gaze network and target-free causal state estimator."""
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
def torch_optical(xy,c):
    q=(xy-c[:,:2])/c[:,2:3]
    q=q/torch.sqrt(q.square().sum(1,keepdim=True).clamp_min(1))
    z=c[:,12:13]*torch.sqrt((1-q.square().sum(1,keepdim=True)).clamp_min(0)+1e-6)
    ray=F.normalize(torch.bmm(torch.cat([q,z],1)[:,None,:],c[:,3:12].reshape(-1,3,3))[:,0],dim=1)
    return torch.rad2deg(torch.stack([torch.atan2(ray[:,0],ray[:,2]),-torch.asin(ray[:,1].clamp(-.999999,.999999))],1))
class Gaze(nn.Module):
    def __init__(self,subjects):
        super().__init__()
        self.backbone=nn.Sequential(nn.Conv2d(4,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,24,5,padding=2),nn.SiLU(),
                    nn.Conv2d(24,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,1,1),nn.Flatten())
        self.quality=nn.Sequential(nn.Linear(24,32),nn.SiLU(),nn.Linear(32,4))
        # index 0 is a new subject without a calibrated offset
        self.kappa=nn.Embedding(subjects+1,2,padding_idx=0)
        nn.init.zeros_(self.kappa.weight)
        self.register_buffer('grid',torch.cartesian_prod(torch.arange(32),torch.arange(32)).flip(1).float()*4+1.5)
    def forward(self,counts,camera,uid):
        a=counts.float().log1p().contiguous(memory_format=torch.channels_last)
        h=self.backbone[:6](a)
        logits=self.backbone[6:](h)
        peak=self.grid[logits.argmax(1)]
        local=(self.grid[None]-peak[:,None]).square().sum(2)<=144.
        prob=logits.masked_fill(~local,-1e6).softmax(1)
        center=prob@self.grid
        # Quality supervision cannot backpropagate into the backbone.
        with torch.no_grad():
            feat=torch.bmm(prob[:,None,:],h.flatten(2).transpose(1,2)).squeeze(1)
            summary=torch.cat([feat,a.mean((2,3))*20,a.amax((2,3))],dim=1)
        aux=self.quality(summary)
        sigma=.65+15.35*torch.sigmoid(aux[:,:2]-.65)
        bias=6*torch.tanh(self.kappa(uid)/6)
        raw=torch_optical(center,camera)
        return dict(center=center,heat=logits,sd=sigma,blink=aux[:,2],off=aux[:,3],
                    optical=raw,gaze=raw+bias,kappa=bias)
    def objective(self,out,xy,gaze,w,blink,off,prior):
        label=(-((self.grid[None]-xy[:,None])**2).sum(-1)/18).softmax(1)
        ce=-(label*out['heat'].log_softmax(1)).sum(1)
        r=out['center']-xy
        sd=out['sd']
        # Gaussian heteroscedastic NLL with detached residual for variance learning.
        # The mean receives capped precision-weighted robust gradients (including the heatmap).
        err=r.detach().clamp(-24,24)
        nll=(.5*(err/sd).square()+sd.log()).mean(1)
        ivar=(4./sd.detach()).square().clamp(.09,2.5)
        loss_xy=(F.smooth_l1_loss(r,torch.zeros_like(r),reduction='none',beta=3.)*ivar).mean(1)
        dg=out['gaze']-gaze
        angle=F.smooth_l1_loss(dg,torch.zeros_like(dg),reduction='none',beta=4.).mean(1)
        conf=ivar.mean(1)
        denom=w.sum().clamp_min(1.)
        loc=((conf*ce+.018*loss_xy+.005*conf*angle)*w).sum()/denom
        anchor=((out['kappa']-prior).square().mean(1)*w).sum()/denom
        # Only the separate reliability head sees rejected frames.
        reject=F.binary_cross_entropy_with_logits(out['blink'],blink)+F.binary_cross_entropy_with_logits(out['off'],off)
        return loc+.14*(nll*w).sum()/denom+.04*anchor+.18*reject
class Tracker:
    """Streaming constant-velocity Kalman filter. State is reset at stream boundaries."""
    def __init__(self):
        self.last=None
    def step(self,t_us,observation,sd_deg,blink):
        dt=0 if self.last is None else (int(t_us)-self.last)*1e-6
        if self.last is None or dt<=0 or dt>.095:
            self.x=np.array(observation,dtype=float).copy();self.v=np.zeros(2)
            self.a=np.full(2,100.);self.b=np.zeros(2);self.c=np.full(2,2500.)
            self.last=int(t_us)
            return self.x.copy()
        self.last=int(t_us)
        # Drop a likely occluded observation, but always emit the predicted state.
        damp=np.exp(-dt/.09)
        self.x+=dt*self.v;self.v*=damp
        a=self.a+2*dt*self.b+dt*dt*self.c+120*dt
        b=damp*(self.b+dt*self.c)
        c=damp*damp*self.c+dt*22000
        if blink>=.65:
            self.a,self.b,self.c=a,b,c
        else:
            r=np.maximum(1.,np.asarray(sd_deg)**2)/(1.-blink)**2
            s=a+r;innovation=observation-self.x
            self.x+=a/s*innovation;self.v+=b/s*innovation
            self.a=a*r/s;self.b=b*r/s;self.c=c-b*b/s
        return self.x.copy()
def track(t,rec,angles,sd,prob,camera):
    result=np.empty_like(angles,dtype=float)
    for j,q in enumerate(rec):
        if j==0 or q!=rec[j-1]:flt=Tracker()
        err=np.rad2deg(sd[j]/camera[j,2])
        result[j]=flt.step(t[j],angles[j],err,prob[j])
    return result
@torch.inference_mode()
def predict(net,counts,camera,subject,device,batch=256):
    net.eval()
    rows=[]
    for j in range(0,len(counts),batch):
        sl=slice(j,j+batch)
        o=net(torch.as_tensor(counts[sl],device=device),torch.as_tensor(camera[sl],dtype=torch.float32,device=device),
              torch.as_tensor(subject[sl],device=device,dtype=torch.long))
        rows.append({k:q.cpu().numpy() for k,q in o.items() if k!='heat'})
    out={k:np.concatenate([row[k] for row in rows]) for k in rows[0]}
    for k in ('blink','off'):out[k]=1/(1+np.exp(-out[k].clip(-40,40)))
    return out

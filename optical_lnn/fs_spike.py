"""Polarity-separated event histograms, spiking recurrence and a joint LNN."""
import hashlib,json
from fs_source import RUN
from fs_events import H,W,L
from cc_train import cuda,np,torch,links,sync
from cc_spectrum import Spectrum
from torch import nn
import torch.nn.functional as F

def event_tensor(a,raw=False):
    bins=[1080000,600000,280000,120000,40000,0]
    out=np.empty((len(a['user']),len(bins)-1,L),'u1')
    logs={(it['user'],it['eye']):it for it in json.loads((RUN/'event_sources.json').read_text())}
    for u in np.unique(a['user']):
        for side in (0,1):
            i=np.flatnonzero((a['user']==u)&(a['eye']==side))
            if raw:
                from fs_events import build
                info,ind,ev=build(u,side,False)
            else:
                with np.load(RUN/'events'/f'{u}_{side}.npz') as f:ind,ev=f['index'],f['value']
            assert hashlib.sha256(ev.tobytes()).hexdigest()==logs[u,side]['counts_sha']
            pick=np.searchsorted(ind,a['index'][i])
            np.testing.assert_array_equal(ind[pick],a['index'][i])
            t=a['ts'][i]
            new=(np.diff(a['split'][i])!=0)|(np.diff(t)>100000)|(np.diff(a['index'][i])!=1)
            start=np.maximum.accumulate(np.where(np.r_[True,new],np.arange(len(i)),0))
            counts=np.pad(ev[pick],((1,0),(0,0))).cumsum(0,dtype='i4')
            ends=[np.maximum(start,np.searchsorted(t,t-lag,side='right')) for lag in bins]
            np.testing.assert_array_equal(ends[-1],np.arange(len(i))+1)
            for j,(l,r) in enumerate(zip(ends,ends[1:])):
                v=counts[r]-counts[l]
                assert (v>=0).all()
                out[i,j]=np.rint(18.*np.log1p(v.astype('f4'))).clip(0,255).astype('u1')
    return cuda(out)

class SOnly:
    def args(self,ids,fx):
        i=torch.stack((ids,self.link[ids]),dim=1)
        return self.ev[i],fx

def snn_pool(a):
    p=SOnly()
    p.a=a
    l,c=links(a)
    p.clock=sync(a,c)
    p.link=cuda(l)
    p.val=np.flatnonzero(a['split']==1)
    p.cal=np.flatnonzero(a['cal'])
    return p

class Spikes(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(L,96)
        self.gain=nn.LayerNorm(96)
        self.leak=nn.Parameter(torch.zeros(96))
        self.read=nn.Sequential(nn.Linear(5*96,96),nn.SiLU())
    def forward(self,counts,mirror):
        b=counts.shape[0]
        x=counts.reshape(b,2,5,2,H,W)
        x=torch.where(mirror[:,None,None,None,None,None],x.flip(-1),x)
        x=x.reshape(b,2,5,L).float()/65.
        current=self.gain(self.input(x))
        voltage=current.new_zeros((b,2,96))
        discharge=[]
        for i in range(5):
            voltage=voltage*self.leak.sigmoid()+current[:,:,i]
            soft=torch.sigmoid(2.*(voltage-.65))
            hard=(voltage>=.65).float()
            discharge.append(hard+(soft-soft.detach()))
            voltage=voltage-.65*hard.detach()
        return self.read(torch.cat(discharge,dim=-1)).flatten(1)

class Spiking(nn.Module):
    def __init__(self):
        super().__init__()
        self.spike=Spikes()
        self.pose=nn.Sequential(nn.Linear(192,96),nn.SiLU(),nn.Linear(96,2))
    def forward(self,event,fx):
        mirror=fx[:,0]>0
        h=self.spike(event,mirror)
        x,y=self.pose(h).unbind(-1)
        return F.normalize(torch.stack([torch.where(mirror,-x,x),y,torch.ones_like(y)],dim=-1),dim=-1)

class Joint(Spectrum):
    def __init__(self,kind,n):
        super().__init__(kind,n)
        self.spike=Spikes()
        self.event_head=nn.Sequential(nn.Linear(195,64),nn.SiLU(),nn.Linear(64,3))

    def forward(self,*args):
        base=super().forward(*args[:-1])
        n=len(base)
        mirror=args[4][:n,0]>0
        h=self.spike(args[-1][:n],mirror)
        parity=torch.where(mirror[:,None],self.parity[:3],1.)
        delta=self.event_head(torch.cat([base*parity,h],dim=-1))
        return F.normalize(base+.14*delta.tanh()*parity,dim=-1)

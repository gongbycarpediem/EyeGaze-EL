"""Fuse predicted screen directions with up to 200 ms of their past evolution."""
import sys,fs_fit
from fs_fit import *
from fs_source import VALID
from fs_legacy import project
from cc_train import unit
from torch import nn
from torch.nn import functional as F

KEY=('user','eye','index','ts')

def combine(x):
    t=x['ts']
    i=np.arange(len(t))
    starts=np.r_[True,(np.diff(t)<=0)|(np.diff(t)>100000)|(np.diff(x['user'])!=0)|
              (np.diff(x['eye'])!=0)|(np.diff(x['index'])!=1)]
    first=np.maximum.accumulate(np.where(starts,i,0))
    k=np.maximum(first[:,None],i[:,None]-np.arange(4,-1,-1))
    k=np.where(t[:,None]-t[k]<=200000,k,i[:,None])
    dirs=np.stack([screen(x[key]) for key in ('LNN','Gated')],axis=1)
    return cuda(dirs.astype('f4')[k])

class Track:
    def args(self,ids,fx):
        x=self.features[ids]
        if self.train_mode:
            jitter=self.distortion[ids]*fx[:,1:2,None,None]
            x=F.normalize(x+jitter,dim=-1)
        return x,fx

class FuseTracks(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('flip',torch.tensor([-1.,1.,1.]))
        self.register_buffer('freq',torch.randn(3,192)*torch.logspace(0.,1.85,192))
        self.trend=nn.Sequential(nn.Linear(36,80),nn.SiLU(),nn.Linear(80,32),nn.SiLU())
        self.step=nn.Linear(32,4)
        self.correct=nn.Sequential(nn.Linear(384+32,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,3))
    def forward(self,x,fx):
        flip=torch.where(fx[:,:1]>0,self.flip,1.)
        h=x*flip[:,None,None,:]
        r=h[:,-1]
        diff=(15.*(h-h[:,-1:,:1])).asinh()
        feat=self.trend(torch.cat((r.flatten(1),diff.flatten(1)),1))
        step=self.step(feat)
        center=F.normalize(torch.lerp(r[:,0],r[:,1],step[:,:1].sigmoid())+.15*step[:,1:].tanh(),dim=-1)
        phase=center@self.freq
        vals=torch.cat([phase.cos(),phase.sin(),feat],dim=1)
        return F.normalize(flip*(center+.085*self.correct(vals).tanh()),dim=-1)

def fit_tracks():
    a=labels('train')
    assert token(a)==json.loads((RUN/'population.json').read_text())['train']['sha']
    f=RUN/'inputs/train.npz'
    s=dict(np.load(f))
    for k in KEY:np.testing.assert_array_equal(s[k],a[k])
    assert set(s)==set([*KEY,'LNN','Gated'])
    p=Track();p.a=a;p.train_mode=True
    p.train=np.flatnonzero(a['label'])
    p.tr=cuda(p.train)
    p.target=cuda(screen(a['xy'][p.train]).astype('f4'))
    p.features=combine(s)
    torch.manual_seed(712)
    p.distortion=(.017*torch.randn(len(s['user']),1,1,3,device='cuda')+
                  .008*torch.randn(len(s['user']),1,2,3,device='cuda'))
    save(RUN/'temporal_source.json',dict(code=sha(__file__),train_input=sha(f),material=sha(HERE/'fs_material.py')))
    fs_fit.network=lambda kind,data:FuseTracks()
    for seed in (9501,9502):fs_fit.run('Temporal',p,seed,32)

def predict_tracks(write=False):
    info=dict(np.load(RUN/'LNN.npz'))
    alt=dict(np.load(RUN/'Gated.npz'))
    for k in KEY:np.testing.assert_array_equal(info[k],alt[k])
    assert np.unique(info['user']).tolist()==VALID
    aux=info.pop('pred_xy')
    p=Track();p.train_mode=False
    p.features=combine(dict(info,LNN=aux,Gated=alt['pred_xy']))
    result={}
    vals=[]
    ids=np.arange(len(aux))
    for seed in (9501,9502):
        d=RUN/f'Temporal_{seed}'
        m=json.loads((d/'done.json').read_text())
        torch.manual_seed(seed)
        net=FuseTracks().cuda()
        assert z.fingerprint(net)==m['initial'] and sha(d/'net.pt')==m['weights']
        net.load_state_dict(torch.load(d/'net.pt',weights_only=True))
        assert z.fingerprint(net)==m['final']
        v=unit(z.predict(net,p,ids)+z.predict(net,p,ids,1))
        vals.append(v)
        result[f'Temporal_{seed}']=project(v)
    result['Temporal']=project(unit(np.mean(vals,0)))
    for name,xy in result.items():
        filename=RUN/(name+'.npz')
        if write:
            with filename.open('xb') as f:np.savez_compressed(f,pred_xy=xy,**info)
        else:np.testing.assert_allclose(xy,np.load(filename)['pred_xy'],rtol=0,atol=1.e-5)

if __name__=='__main__':
    torch.set_num_threads(2)
    if '--train' in sys.argv:fit_tracks()
    predict_tracks('--write' in sys.argv)

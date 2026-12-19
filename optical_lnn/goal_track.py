"""Learn motion compensation using current screen positions, never future frames."""
from goal_train import *
from goal_align import make


def track(p):
    a=p.a
    t=a['ts']
    cont=(np.diff(t)>0)&(np.diff(t)<=100000)&(np.diff(a['index'])==1)
    for key in ('user','eye','split'):cont&=np.diff(a[key])==0
    own=np.arange(len(t))
    begin=np.maximum.accumulate(np.where(np.r_[True,~cont],own,0))
    k=own[:,None]-np.array([12,6,2,0])
    active=k>=begin[:,None]
    k=np.maximum(k,begin[:,None])
    active&=(t[:,None]-t[k])<=520000
    assert all(np.all(a[key][k]==a[key][:,None]) for key in ('user','eye','split'))
    dt=np.diff(t[k],axis=1,prepend=t[k[:,:1]]).astype('f4')/120000
    dt[~active]=0
    dt[active&~np.roll(active,1,axis=1)]=0
    p.k,p.dt,p.live=[torch.as_tensor(v,device='cuda') for v in (k,dt,active)]
    return p


class Predictive(Binocular):
    def __init__(self,arm,n):
        super().__init__(arm,n+3)
    def forward(self,patch,geom,dt,active,fx):
        # Velocity clue: derivatives on nonuniform current/past time gaps.
        diff=torch.diff(geom[:,:,:,:3],dim=1,prepend=geom[:,:1,:,:3])
        slope=diff/dt.clamp_min(.5)[:,:,None,None]
        prev=torch.roll(active,1,dims=1)[:,:,None,None]
        v=torch.asinh(16*slope)*prev
        return super().forward(patch,torch.cat([geom,v],-1),dt,active,fx)


if __name__=='__main__':
    torch.set_num_threads(2)
    p=track(setup())
    a=p.a
    p.geom=torch.as_tensor(make(a,np.load(G/'shifts.npy'),p.geom.cpu().numpy(),'multi'),device='cuda')
    p.train=np.where((a['split']==0)&(a['stable']|a['pursuit']))[0]
    p.count=np.bincount(a['user'][p.train])
    assert np.unique(a['user'][p.train]).tolist()==TRAIN and len(p.train)==133337
    p.tr=torch.as_tensor(p.train,device='cuda')
    p.target=torch.as_tensor(screen(a['xy'][p.train]).astype('f4'),device='cuda')
    for seed in SEEDS:fit(p,'tracking',seed,model=Predictive,epochs=64)

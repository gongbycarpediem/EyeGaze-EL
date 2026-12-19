"""Repeat the selected three architectures with independent training seeds."""
from goal_geometry import *
from goal_track import track,Predictive

if __name__=='__main__':
    torch.set_num_threads(2)
    p=setup()
    raw=p.geom
    s=np.load(G/'shifts.npy')
    fixed=p.train
    y=p.target
    a=p.a
    windows=(p.k,p.dt,p.live)
    high=torch.as_tensor(optics(a,s),device='cuda')
    speed=torch.as_tensor(make(a,s,raw.cpu().numpy(),'multi'),device='cuda')
    moving=np.flatnonzero((a['split']==0)&(a['stable']|a['pursuit']))
    yy=torch.as_tensor(screen(a['xy'][moving]).astype('f4'),device='cuda')
    for seed in ((6801,6802,6803) if '--third' in sys.argv else (6701,6702,6703)):
        p.k,p.dt,p.live=windows
        p.train=fixed;p.tr=torch.as_tensor(fixed,device='cuda');p.target=y
        p.count=np.bincount(a['user'][p.train])
        p.geom=raw
        fit(p,'dual',seed)
        p.geom=high
        fit(p,'high',seed)
        track(p)
        p.geom=speed
        p.train=moving;p.tr=torch.as_tensor(moving,device='cuda');p.target=yy
        p.count=np.bincount(a['user'][p.train])
        fit(p,'tracking',seed,model=Predictive,epochs=64)

"""Use high-viewpoint CAL features with causal speed and pursuit supervision."""
from goal_track import *
from goal_geometry import optics


if __name__=='__main__':
    torch.set_num_threads(2)
    p=track(setup())
    a=p.a
    p.geom=torch.as_tensor(optics(a,np.load(G/'shifts.npy')),device='cuda')
    p.train=np.where((a['split']==0)&(a['stable']|a['pursuit']))[0]
    p.count=np.bincount(a['user'][p.train])
    assert np.unique(a['user'][p.train]).tolist()==TRAIN and len(p.train)==133337
    p.tr=torch.as_tensor(p.train,device='cuda')
    p.target=torch.as_tensor(screen(a['xy'][p.train]).astype('f4'),device='cuda')
    for seed in SEEDS:fit(p,'velocity',seed,model=Predictive,epochs=64)

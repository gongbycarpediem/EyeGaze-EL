"""Estimate the optical mapping from a high eye position; retain score geometry."""
from goal_align import *


def high(spot,cal,xy,side):
    origin=np.array([65.*(1-2*side),180.])
    m=calibrate(spot[cal],xy+origin)
    d=adjust(describe(spot,m),m)
    def centered(p):
        h=400*np.hypot(1920,1080)/1016
        return unit(np.c_[p[:,:2]-origin[None,:]/h*p[:,2:],p[:,2]])
    a=centered(d[:,:3])
    b=centered(d[:,:3]+np.sinh(d[:,3:6])/4)
    return np.c_[a,np.arcsinh(4*(b-a)),d[:,6:]].astype('f4')


def optics(a,shift):
    result=np.zeros((len(shift),29),'f4')
    for u in np.unique(a['user']):
        for s in (0,1):
            i=(a['user']==u)&(a['eye']==s)
            spot=a['aux'][i].copy()
            cal=a['cal'][i]
            xy=a['xy'][i][cal]
            old=high(spot,cal,xy,s)
            spot[:,:2]-=shift[i,0]
            new=high(spot,cal,xy,s)
            signal=np.concatenate([shift[i]/10,np.zeros_like(shift[i,:,:1])],axis=2).reshape(len(new),6)
            result[i]=np.c_[new,signal,np.arcsinh(5*(old[:,:3]-new[:,:3])),old[:,3:6]]
    return result


if __name__=='__main__':
    torch.set_num_threads(2)
    p=setup()
    p.geom=torch.as_tensor(optics(p.a,np.load(G/'shifts.npy')),device='cuda')
    for seed in SEEDS:fit(p,'high',seed)

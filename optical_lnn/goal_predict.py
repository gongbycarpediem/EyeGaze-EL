"""Inference-only post calibration. These functions take no scored coordinates."""
import numpy as np
from zero_metrics import unit,angular


def target(p):
    return unit(np.c_[p.astype(float)-[960,540],np.full(len(p),400*np.hypot(1920,1080)/1016.)])


def refine(v,c,cal_xy,cal_u,users,scale=.6,reg=.30):
    """Correct a smooth residual, estimated ONLY at the original CAL points."""
    out=np.zeros_like(v)
    for u in np.unique(users):
        t=users==u
        ids=cal_u==u
        pts=np.unique(cal_xy[ids],axis=0)
        src=unit(np.stack([np.median(c[ids&(cal_xy==p).all(1)],axis=0) for p in pts]))
        dst=target(pts)
        k=lambda rays:np.exp((rays@src.T-1.)/scale**2)
        w=reg*(1+(angular(src,dst)/6.)**4)
        chg=np.linalg.solve(k(src)+np.diag(w),dst-src)
        out[t]=unit(v[t]+k(v[t])@chg)
    return out


def smooth(x,u,eye,index,t,n=5):
    new=(np.diff(u)!=0)|(np.diff(eye)!=0)|(np.diff(index)!=1)|(np.diff(t)>100000)|(np.diff(t)<=0)
    begin=np.maximum.accumulate(np.where(np.r_[True,new],np.arange(len(t)),0))
    k=np.maximum(np.arange(len(t))[:,None]-np.arange(n),begin[:,None])
    assert np.all(t[k]<=t[:,None])
    return unit(np.median(x[k],axis=1))


def frame(v,c,cal_xy,cal_u,user,eye,index,t,grid):
    refined=refine(v,c,cal_xy,cal_u,user)
    avg=smooth(refined,user,eye,index,t)
    points=target(grid)
    snap=lambda x:points[(x@points.T).argmax(1)]
    return dict(raw=v,raw_grid=snap(v),correct=refined,correct_grid=snap(refined),
                smooth=avg,smooth_grid=snap(avg))

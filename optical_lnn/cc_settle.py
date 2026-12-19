"""Robust smoothing using only image predictions up to the current sample."""
from cc_noise import *

def settle(x,m,secs=.65,width=2.25):
    u,eye,index,t=(m[k] for k in ('user','eye','index','ts'))
    z=smooth(x,u,eye,index,t,n=3)
    split=(np.diff(u)!=0)|(np.diff(eye)!=0)|(np.diff(index)!=1)|(np.diff(t)>100000)|(np.diff(t)<=0)
    start=np.maximum.accumulate(np.where(np.r_[True,split],np.arange(len(t)),0))
    idx=np.arange(len(t))
    weight=np.ones(len(x))
    num=z.copy()
    den=weight.copy()
    for j in range(1,36):
        k=np.maximum(idx-j,start)
        dist=np.sum((z-z[k])**2,axis=1)
        weight=np.minimum(weight,np.exp(-dist/np.deg2rad(width)**2))
        w=weight*np.exp(-((t-t[k])/(1e6*secs))**2)*(idx-j>=start)
        num+=w[:,None]*z[k]
        den+=w
    return unit(num/den[:,None])

if __name__=='__main__':
    import sys
    m=dict(np.load(DEST/'cal_keys.npz'),**np.load(DEST/'shift_keys.npz'))
    v,c=groups(sys.argv[1:] or 'limb adapt support move affine slip wide field'.split())
    for args in ((),(.35,1.5),(1.,4.)):
        s=score(noise(settle(v,m,*args),c,m),m)
        print(args,round(s['macro'],5),[round(q['mean'],4) for q in s['users'].values()])

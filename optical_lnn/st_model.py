"""Decoder for the familiar-location task. No evaluation labels or flags."""
from pathlib import Path
import numpy as np

def directions(p):
    a=np.column_stack([p-np.array([960.,540.]),np.full(len(p),400.*np.hypot(1920,1080)/1016.)])
    return a/np.linalg.norm(a,axis=-1,keepdims=True)

def fit_positions(train):
    with np.load(train) as f:
        assert np.unique(f['user']).tolist()==[1,*range(4,21)]
        assert f['static'].sum()==51001
        return np.unique(f['pos'][f['static']],axis=0)

def decode(x,positions):
    return positions[(x@directions(positions).T).argmax(1)]

def drift(x,positions,user,eye,t,index,reg=1.,seconds=60.):
    out=x.copy()
    candidates=directions(positions)
    for u in np.unique(user):
        for e in (0,1):
            i=np.flatnonzero((user==u)&(eye==e))
            a=x[i]
            d=a@candidates.T
            j=d.argmax(1)
            best=np.rad2deg(np.arccos(d.max(1).clip(-1,1)))
            second=np.rad2deg(np.arccos(np.partition(d,-2)[:,-2].clip(-1,1)))
            sample=np.arange(len(i))
            recent=np.maximum(sample[:,None]-np.arange(6),0)
            stable=np.max(np.linalg.norm(a[recent]-a[:,None],axis=-1),axis=1)<np.deg2rad(1.5)
            stable&=(index[i]-index[i[recent[:,-1]]]==5)&(t[i]-t[i[recent[:,-1]]]<350000)
            decay=np.exp((t[i]-t[i[0]])/(1e6*seconds))
            w=decay*stable/25.*np.minimum(1.,(second-best)/2.)*np.exp(-best**2/9.)
            h=a[:,0]/.65
            v=a[:,1]/.40
            f=np.stack([np.ones(len(a)),h,v,h*v,h*h-.4,v*v-.4],1)
            def prefix(b):
                s=np.cumsum((w[:,None]*f)[:,:,None]*b[:,None,:],axis=0)
                return np.concatenate([np.zeros_like(s[:1]),s[:-1]])/decay[:,None,None]
            A=prefix(f)+reg*np.eye(f.shape[1])
            b=prefix(candidates[j]-a)
            g=a+np.einsum('ni,nij->nj',f,np.linalg.solve(A,b))
            out[i]=g/np.linalg.norm(g,axis=1,keepdims=True)
    return out

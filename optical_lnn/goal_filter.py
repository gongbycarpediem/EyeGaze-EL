"""Causal residual calibration using only confidently predicted grid fixations."""
from goal_gate import *


def learn(r,meta,reg=5.,envelope=45.,mode='confidence'):
    grid=target(meta['grid'])
    refined=np.empty_like(r)
    for u in np.unique(meta['user']):
        for side in (0,1):
            ix=np.flatnonzero((meta['user']==u)&(meta['eye']==side))
            x=r[ix]
            t=meta['ts'][ix]
            a,b=x[:,0]*1.8,x[:,1]*3.0
            f=np.stack([np.ones(len(x)),a,b,a*b*.7,a**2-.4,b**2-.4],axis=1)
            dot=x@grid.T
            best=np.argmax(dot,axis=1)
            two=np.partition(dot,-2)[:,-2]
            err=angular(x,grid[best])
            margin=np.degrees(np.arccos(two.clip(-1,1)))-err
            k=np.maximum(np.arange(len(ix))-6,0)
            valid=(angular(x,x[k])<=1.5)&(t-t[k]<=350000)
            if mode=='confidence':
                w=valid*np.clip(margin/2,0,1)*np.exp(-err**2/18.)
            elif mode=='uniform':w=valid
            else:raise ValueError(mode)
            # Strictly prior observations. Ridge prior of zero; continuous time forgetting.
            decay=np.exp((t-t[0])*1e-6/envelope)
            mix=(decay*w/25.)[:,None]*f
            def accumulate(v):
                s=np.cumsum(v,axis=0)
                return (s-v)/decay[:,None,None]
            X=accumulate(mix[:,:,None]*f[:,None,:])
            Y=accumulate(mix[:,:,None]*(grid[best]-x)[:,None,:])
            est=np.linalg.solve(X+reg*np.eye(X.shape[1]),Y)
            refined[ix]=unit(x+np.einsum('ni,nij->nj',f,est))
    return refined,grid[(refined@grid.T).argmax(1)]


if __name__=='__main__':
    import sys,json
    from goal_score import G,OUT,evaluate
    a=dict(np.load(OUT/'raw.npz'));meta=metadata(a,json.loads((G/'clock.json').read_text()))
    v=a['split']==1;s=a['stable'][v];y=target(a['xy'][v][s])
    for key in sys.argv[1:] or ['dual+high+tracking','dual+high+tracking+aug']:
        h=hypotheses(*make(key),meta)
        z,_=evidence(h,meta)
        for opt in [(5,45),(2,60),(5,100),(5,45,'uniform')]:
            g,b=learn(z,meta,*opt)
            print(key,opt,round(evaluate(g[s],y,meta['user'][s])['macro'],4),
                  evaluate(b[s],y,meta['user'][s]),flush=True)

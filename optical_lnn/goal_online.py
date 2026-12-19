"""Closed-set tests. No lookup by prompt order, absolute time or true position.

Only this optional decoder has trial windows and a no-repeat assumption.
Each eye is processed independently. Previous predicted positions can be
reassigned internally to match the next direction, past outputs never change.
"""
from goal_grid import linear_sum_assignment,unit
from goal_predict import target
import numpy as np


def groups(q,u,eye):
    ids=np.where((q['user']==u)&(q['eye']==eye)&q['stable'])[0]
    return np.split(ids,np.where(np.diff(q['ts'][ids])>350000)[0]+1)


def match(x,c,distinct):
    cost=1.-x@c.T
    assert len(x)<=len(c) or not distinct
    return linear_sum_assignment(cost)[1] if distinct else cost.argmin(1)


def register(x,c,iterations,distinct):
    n=len(x)
    fixed=np.zeros_like(x)
    if iterations:
        # Slowly varying deformation over direction and recent observations.
        delta=np.arange(n)[:,None]-np.arange(n)
        K=.45*np.exp((x@x.T-1)/.43**2)+.55*np.exp(-abs(delta)/14.)
        H=np.linalg.solve(K+.8*np.eye(n),K)
        for _ in range(iterations):
            g=c[match(unit(x+fixed),c,distinct)]
            fixed=H@(g-x)
    return fixed,match(unit(x+fixed),c,distinct)


def predict(q,p,iterations=2,distinct=True,past=True):
    allrows=[]
    out=np.full(p.shape,np.nan)
    for u in np.unique(q['user']):
        cal=q['cal'][u]
        grid=q['grid']
        if distinct:grid=grid[~np.any(np.all(grid[:,None]==cal,axis=2),axis=1)]
        c=target(grid)
        for eye in (0,1):
            chunks=groups(q,u,eye)
            previous=[]
            if not past:
                x=unit(np.array([np.median(p[ar],axis=0) for ar in chunks]))
                _,ix=register(x,c,iterations,distinct)
                for i,ar in enumerate(chunks):out[ar]=c[ix[i]]
                continue
            for group in chunks:
                recent=unit(np.array([np.median(p[group[:k+1]],axis=0) for k in range(len(group))]))
                # Registration from the preceding observations only, extrapolate
                # their smooth residual to each current frame.
                if iterations and len(previous):
                    prev=np.stack(previous)
                    shift,ix=register(prev,c,iterations,distinct)
                    elapsed=np.arange(len(prev),0,-1)
                    ker=.45*np.exp((recent@prev.T-1)/.43**2)+.55*np.exp(-elapsed/14.)
                    delta=elapsed[:,None]-elapsed
                    K=.45*np.exp((prev@prev.T-1)/.43**2)+.55*np.exp(-abs(delta)/14.)
                    anchor=unit(prev+shift)
                    query=unit(recent+ker@np.linalg.solve(K+.8*np.eye(len(prev)),c[ix]-prev))
                else:anchor=np.array(previous).reshape(-1,3);query=recent
                for t,h in zip(group,query):
                    out[t]=c[match(np.vstack([anchor,h]),c,distinct)[-1]]
                previous.append(recent[-1])
    assert np.isfinite(out[q['stable']]).all()
    return out[q['stable']]


if __name__=='__main__':
    from goal_score import avg,arrays,frame,info,evaluate,OUT,G
    import sys
    a=dict(np.load(OUT/'raw.npz'));q=info(a)
    cfg=arrays(a)
    files=[k for s0 in sys.argv[1:] for k in sorted(G.glob(s0+'_*/pred.npz'))]
    val,cal=avg(files)
    p=frame(val,cal,*cfg)['smooth']
    s=(a['split']==1)&a['stable']
    y=target(a['xy'][s])
    for item in [(0,True,True),(2,True,True),(2,False,True),(0,True,False),(2,True,False)]:
        x=predict(q,p,*item)
        print(item,evaluate(x,y,a['user'][s]),flush=True)

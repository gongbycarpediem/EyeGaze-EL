"""Unordered competition among image-derived dwell events, whole-record mode."""
import numpy as np
from fx_prior import chunks,distance

def split_stream(x,t):
    # Estimate changes in image direction. No stimulus times or known boundaries.
    move=np.zeros(len(x),bool)
    for j,threshold in [(1,2.),(3,3.5)]:
        d=np.linalg.norm(x[j:]-x[:-j],axis=1)*180/np.pi
        move[j:]|=(d>threshold)
    move[1:]|=(np.diff(t)>120000)
    st=np.flatnonzero(~move&np.r_[True,move[:-1]])
    en=1+np.flatnonzero(~move&np.r_[move[1:],True])
    return [(s,e) for s,e in zip(st,en) if e-s>=8]

def pool_events(x,t,events,positions):
    features=[]
    for s,e in events:
        q=x[s:e]
        med=np.median(q,axis=0)
        med/=np.linalg.norm(med)
        rad=np.linalg.norm(q-med,axis=1)*180/np.pi
        wt=np.exp(-(rad/2.)**2)
        w=wt.sum()/22.
        cost=distance(med[None],positions)[0]
        features.append((cost,w))
    return np.stack([k[0]for k in features]),np.array([k[1]for k in features])

def assign(cost,w,penalty):
    from scipy.optimize import linear_sum_assignment
    # Repeated / extra events may take an unconstrained position with a soft cost.
    best=cost.min(1)
    n=len(cost)
    more=np.broadcast_to((best+penalty*w.clip(0.,1.))[:,None],(n,n))
    row,col=linear_sum_assignment(np.c_[cost,more])
    return np.where(col<cost.shape[1],col,cost.argmin(1))

def joint(x,positions,meta,causal,penalty=32.,details=False):
    out=causal.copy()
    stats={}
    for ix in chunks(meta):
        t=meta['ts'][ix]
        d=x[ix]
        events=split_stream(d,t)
        cost,w=pool_events(d,t,events,positions)
        k=assign(cost,w,penalty)
        for q,(s,e) in enumerate(events):
            out[ix[s:e]]=positions[k[q]]
        stats[ix[0]]=dict(ix=ix,events=events,confidence=w,ids=k,cost=cost)
    if details:return out,stats
    return out

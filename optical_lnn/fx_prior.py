"""Causal, unordered visit evidence. Only directions and observation keys enter."""
import numpy as np
from st_model import directions

def chunks(meta):
    assert set(meta)=={'user','eye','ts','index'}
    for user in np.unique(meta['user']):
        for side in (0,1):
            ix=np.flatnonzero((meta['user']==user)&(meta['eye']==side))
            if ix.size: yield ix

def distance(x,positions):
    return np.maximum(0,2*(1-x@directions(positions).T))*(180./np.pi)**2

def visit(x,positions,meta,cost=None,offline=False):
    seen=np.zeros((len(x),len(positions)),'f4')
    for ix in chunks(meta):
        d=distance(x[ix],positions) if cost is None else cost[ix]
        order=np.argpartition(d,1,axis=1)[:,:2]
        row=np.arange(len(ix))
        k=order[:,0]
        gap=np.sqrt(d[row,order[:,1]])-np.sqrt(d[row,k])
        t=meta['ts'][ix]
        last=np.maximum(row-4,0)
        dt=t-t[last]
        speed=np.rad2deg(np.linalg.norm(x[ix]-x[ix[last]],axis=1))
        duration=np.minimum(.04,(t-t[np.maximum(0,row-1)])*1e-6)
        sure=np.minimum(1.,gap/1.5)*np.exp(-speed**2/2)*(dt<250000)
        evidence=np.zeros_like(d,dtype='f4')
        evidence[row,k]=sure*duration
        pref=np.vstack([np.zeros_like(evidence[:1]),np.cumsum(evidence,axis=0)])
        end=np.searchsorted(t,t-2e6)
        count=pref[end]
        if offline:count+=pref[-1]-pref[np.searchsorted(t,t+2e6)]
        seen[ix]=np.minimum(1.,np.maximum(0.,(count-.12)/.28))
    return seen

def classify(x,positions,seen,penalty):
    cost=distance(x,positions)+penalty*seen
    return positions[cost.argmin(1)]

def posterior(x,positions,meta,strength=24.):
    d=distance(x,positions)
    scale=1./directions(positions)[:,2]**2-1.
    penalty=np.minimum(60.,strength*scale*d)
    cost=d
    for _ in range(2):
        memory=visit(x,positions,meta,cost)
        cost=d+penalty*(memory>=.8)
    return cost

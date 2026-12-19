"""Blind event boundaries from velocity; match dwell evidence across a recording."""
from fx_prior import chunks,distance
from fx_segments import assign
import numpy as np

def events(x,time):
    # A short excursion above the velocity threshold separates two dwell events.
    move=np.zeros(len(x),bool)
    for j,threshold in [(2,1.8),(5,3.0)]:
        shift=np.linalg.norm(x[j:]-x[:-j],axis=1)*180/np.pi
        move[j-j//2:len(x)-j//2]|=(shift>threshold)
    move[1:]|=(np.diff(time)>120000)
    st=np.flatnonzero(~move&np.r_[True,move[:-1]])
    en=1+np.flatnonzero(~move&np.r_[move[1:],True])
    return [(s,e) for s,e in zip(st,en) if e-s>=7]

def evidence(x,time,groups,points,temp=4.,pad=5):
    rows=[]
    weights=[]
    dis=distance(x,points)
    for s,e in groups:
        a=max(np.searchsorted(time,time[s]-pad*45000),s-pad)
        data=dis[a:e]
        # Soft minimum; favor an extended stretch close to the position.
        logit=-data/temp
        peak=logit.max(0)
        tot=np.exp(logit-peak).mean(0)
        rows.append(-temp*(peak+np.log(tot)))
        norm=np.linalg.norm(x[s:e]-np.median(x[s:e],0),axis=1)*180/np.pi
        w=np.exp(-(norm/3.)**2).mean()**2*min(1.,(e-s)/16.)
        weights.append(w)
    return np.stack(rows),np.array(weights)

def decode_events(x,points,meta,cal,causal,penalty=32.,temp=4.,pad=5,details=False):
    out=causal.copy()
    stats={}
    for ix in chunks(meta):
        t=meta['ts'][ix]
        v=x[ix]
        ev=events(v,t)
        cost,w=evidence(v,t,ev,points,temp,pad)
        # Own calibration points are already confirmed observations.
        obs=set(map(tuple,cal['cal_xy'][cal['cal_user']==meta['user'][ix[0]]]))
        occupied=np.array([tuple(p) in obs for p in points])
        # CAL counts as a perfect observed event which may compete for a position.
        ac=np.full((occupied.sum(),len(points)),1e5)
        ac[np.arange(len(ac)),np.flatnonzero(occupied)]=0.
        k=assign(np.r_[cost,ac],np.r_[w,np.ones(len(ac))],penalty)[:len(ev)]
        for j,(s,e) in enumerate(ev):
            out[ix[s:e]]=points[k[j]]
        stats[ix[0]]=dict(ix=ix,ev=ev,w=w,k=k,cost=cost)
    if details:return out,stats
    return out

def extend(x,meta,points,prior,stats,width=.34,guard=.42,angle=.1):
    out=prior.copy()
    for item in stats.values():
        ix=item['ix']
        t=meta['ts'][ix]
        score=np.full(len(ix),-np.inf)
        for (s,e),w,k in zip(item['ev'],item['w'],item['k']):
            if w<.36:continue
            first=t[s];last=t[e-1]
            beg=np.searchsorted(t,first-guard*1.e6)
            end=np.searchsorted(t,last+guard*1.e6)
            j=np.arange(beg,end)
            dt=np.maximum(0,np.maximum(first-t[j],t[j]-last))*1.e-6
            error=distance(x[ix[j]],points[k:k+1]).ravel()
            trust=np.log(w)-(dt/width)**2-angle*np.log1p(error)
            ok=trust>score[j]
            score[j[ok]]=trust[ok]
            out[ix[j[ok]]]=points[k]
    return out

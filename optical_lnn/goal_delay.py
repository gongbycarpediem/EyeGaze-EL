"""Estimate empirical step response from TRAIN only. Not physiological latency."""
from goal_train import *


def delay():
    a=dict(np.load(OUT/'raw.npz'))
    x=np.load(OUT/'features.npy')[:,:3].astype('d')
    changes=[]
    trace=[]
    grid=np.arange(0,1400001,40000)
    for u in TRAIN:
        for side in (0,1):
            ix=np.where((a['user']==u)&(a['eye']==side))[0]
            xy=a['xy'][ix]
            bd=np.flatnonzero((xy[1:]!=xy[:-1]).any(1))+1
            groups=np.split(ix,bd)
            for one,two in zip(groups[:-1],groups[1:]):
                before=one[a['stable'][one]]
                end=two[a['stable'][two]]
                if min(len(before),len(end))<8:continue
                start,post=unit(np.median(x[before],0)),unit(np.median(x[end],0))
                d=post-start
                if np.linalg.norm(d)<.17:continue
                # Normalize by the actually observed movement, never by target accuracy.
                t=a['ts'][two]-a['ts'][two[0]]
                val=((x[two]-start)@d)/(d@d)
                val=np.interp(grid,t,val)
                trace.append(val)
                def first(r):
                    at=np.where((val[1:]>=r)&(val[:-1]>=r))[0]
                    return grid[at[0]]/1000 if len(at) else 1440.
                changes.append((u,side,first(.1),first(.5),first(.9)))
    change=np.array(changes)
    h={}
    h['n_events']=len(change)
    h['unresolved_90']=int((change[:,4]>=1440).sum())
    h['time_ms']=grid.tolist()
    h['time_ms']=[t/1000 for t in h['time_ms']]
    h['med_progress']=np.median(trace,axis=0).tolist()
    h['quantiles']={str(i):np.percentile(change[:,2:],i,axis=0).tolist() for i in (25,50,75,90,95)}
    h['first_90_by_1s']=float(np.mean(change[:,4]<=1000))
    h['late_progress_under90']=float((np.asarray(trace)[:,25:]<.9).mean())
    h['subjects']=TRAIN
    save(G/'delay.json',h)
    print(h['n_events'],h['quantiles'],h['first_90_by_1s'],h['late_progress_under90'])


def extend(p):
    # Use a wider set of time scales, but no target-dependent history.
    # This always stays within 800 ms of the current row.
    a=p.a
    t=a['ts']
    cont=(np.diff(t)>0)&(np.diff(t)<=100000)&(np.diff(a['index'])==1)
    for key in ('user','eye','split'):cont&=np.diff(a[key])==0
    own=np.arange(len(t))
    begin=np.maximum.accumulate(np.where(np.r_[True,~cont],own,0))
    k=own[:,None]-np.array([19,9,3,0])
    active=k>=begin[:,None]
    k=np.maximum(k,begin[:,None])
    active&=(t[:,None]-t[k])<=800000
    assert all(np.all(a[key][k]==a[key][:,None]) for key in ('user','eye','split'))
    dt=np.diff(t[k],axis=1,prepend=t[k[:,:1]]).astype('f4')/160000
    dt[~active]=0
    dt[active&~np.roll(active,1,axis=1)]=0
    p.k,p.dt,p.live=[torch.as_tensor(v,device='cuda') for v in (k,dt,active)]
    return p


if __name__=='__main__':
    from goal_align import make
    delay()
    torch.set_num_threads(2)
    p=extend(setup())
    p.geom=torch.as_tensor(make(p.a,np.load(G/'shifts.npy'),p.geom.cpu().numpy(),'multi'),device='cuda')
    for s in SEEDS:fit(p,'slow',s)

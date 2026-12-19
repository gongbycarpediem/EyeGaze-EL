"""Calibrated hypotheses and causal, unsupervised grid evidence. Repeats allowed."""
from goal_drift import *


def hypotheses(v,c,extended,meta):
    args=(meta['cal_xy'],meta['cal_user'],meta['user'])
    v=smooth(v,meta['user'],meta['eye'],meta['index'],meta['ts'])
    options=[]
    for support in (extended,c):
        options.append(refine(v,support,*args))
        for tscale in (.5,1.5):
            options.append(axis(v,support,*args,meta['ts'],meta['cal_ts'],tscale,90.))
    return np.stack(options)


def evidence(pred,meta,temperature=2.):
    # Experts are scored by fit to ANY of the grid points, never to the
    # displayed positions. Same priors and update for every user and eye.
    grid=target(meta['grid'])
    e=np.stack([np.minimum(16.,angular(v,grid[(v@grid.T).argmax(1)])**2) for v in pred])
    out=np.empty_like(pred[0])
    prior=np.tile([.5,.1,.1,.2,.05,.05],len(pred)//6)
    for u in np.unique(meta['user']):
        for side in (0,1):
            i=np.flatnonzero((meta['user']==u)&(meta['eye']==side))
            # An eye-image-only movement threshold. No trial or score-window input.
            center=unit(pred[:,i].mean(0))
            k=np.maximum(np.arange(len(i))-6,0)
            ok=(meta['ts'][i]-meta['ts'][i[k]]<310000)&(angular(center,center[k])<1.5)
            totals=np.cumsum(e[:,i].T*(ok[:,None]/25.),0)
            log_w=np.log(prior)-totals/temperature
            coef=np.exp(log_w-log_w.max(1,keepdims=True))
            out[i]=unit((coef[:,:,None]*pred[:,i].transpose(1,0,2)).sum(1))
    return out,grid[(out@grid.T).argmax(1)]


def metadata(a,clock):
    t=sync(a,clock)
    v=a['split']==1
    fit=a['split']==2
    tr=(a['split']==0)&a['stable']
    return dict(user=a['user'][v],eye=a['eye'][v],ts=t[v],index=a['index'][v],
          cal_ts=t[fit],cal_user=a['user'][fit],cal_xy=a['xy'][fit],grid=np.unique(a['xy'][tr],axis=0))


def make(arms,seeds=(6601,6602,6603)):
    from goal_score import G,avg
    files=[G/f'{term}_{seed}'/'pred.npz' for term in arms.split('+') for seed in seeds]
    v,c=avg(files)
    with np.load(G/'extended_cal.npz') as z:
        ext=unit(np.mean([unit(z[p.parent.name]) for p in files],0))
    return v,c,ext


if __name__=='__main__':
    import sys,json
    from goal_score import G,OUT,evaluate
    a=dict(np.load(OUT/'raw.npz'))
    meta=metadata(a,json.loads((G/'clock.json').read_text()))
    v=a['split']==1
    s=a['stable'][v]
    y=target(a['xy'][v][s])
    for key in sys.argv[1:] or ['dual+high+tracking','dual+high+tracking+aug']:
        h=hypotheses(*make(key),meta)
        for t in (2.,.5,5.):
            a0,b0=evidence(h,meta,t)
            r=evaluate(a0[s],y,meta['user'][s])
            q=evaluate(b0[s],y,meta['user'][s])
            print(key,t,round(r['macro'],4),q,flush=True)

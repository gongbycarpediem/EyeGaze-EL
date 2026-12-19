"""Optional closed-set, unordered static-grid decoding. No evaluation xy input."""
import json
from zero_cal import screen,unit
from scipy.optimize import linear_sum_assignment
from zero_metrics import angular,OUT
import numpy as np

G=OUT.parent/'one_degree'


def info(a):
    v=a['split']==1
    tr=(a['split']==0)&a['stable']
    grid=np.unique(a['xy'][tr],axis=0)
    cal={u:np.unique(a['xy'][(a['user']==u)&a['cal']],axis=0) for u in np.unique(a['user'][v])}
    clocks=json.loads((G/'clock.json').read_text())
    adj=np.array([clocks[str(u)]['offset_us'] for u in a['user'][v]])
    return dict(user=a['user'][v],ts=a['ts'][v]-adj*a['eye'][v],
                stable=a['stable'][v],cal=cal,grid=grid,eye=a['eye'][v])


def bursts(q,u):
    ix=np.where((q['user']==u)&q['stable'])[0]
    ix=ix[np.argsort(q['ts'][ix])]
    groups=np.split(ix,np.flatnonzero(np.diff(q['ts'][ix])>350000)+1)
    return [groups[i] for i in np.random.default_rng(55).permutation(len(groups))]


def assign(pred,c):
    # Blind registration of unordered directions to a set of grid points.
    nn=(pred@c.T).argmax(1)
    ix=linear_sum_assignment(1.-pred@c.T)[1]
    return dict(median=pred,nearest_burst=c[nn],assignment=c[ix])


def decode(p,q,solver=assign):
    # 'snap' uses all TRAIN grid positions, even those also used in CAL.
    c=screen(q['grid'])
    out=dict(raw=p,snap=c[(p@c.T).argmax(1)])
    for u in np.unique(q['user']):
        lists=bursts(q,u)
        cal=q['cal'][u]
        pts=q['grid'][~np.any(np.all(q['grid'][:,None]==cal,axis=2),axis=1)]
        pred=unit(np.array([np.median(p[ids],axis=0) for ids in lists]))
        for k,x in solver(pred,screen(pts)).items():
            if k not in out:out[k]=np.empty_like(p)
            for rows,row in zip(lists,x):out[k][rows]=row
    return {k:pred[q['stable']] for k,pred in out.items()}


def evaluate(pred,y,u):
    e=angular(pred,y)
    groups=[e[u==j] for j in np.unique(u)]
    per=[float(x.mean()) for x in groups]
    return dict(macro=float(np.mean(per)),pooled=float(e.mean()),per=per,
          below_one=float(np.mean([(x<1).mean() for x in groups])),
          p95=float(np.mean([np.percentile(x,95) for x in groups])))


def baseline():
    paths=list(G.glob('dual_*/pred.npz'))
    return unit(np.mean([np.load(d)['val'].astype('d') for d in paths],axis=0))


if __name__=='__main__':
    a=dict(np.load(OUT/'raw.npz'))
    q=info(a)
    pred=decode(baseline(),q)
    ix=(a['split']==1)&a['stable']
    for k,x in pred.items():print(k,evaluate(x,screen(a['xy'][ix]),a['user'][ix]))

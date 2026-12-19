"""Compare candidate binocular methods under identical evaluation masks."""
from goal_grid import G,OUT,evaluate,info,bursts
from goal_predict import *
import json


def arrays(a):
    m=a['split']==2
    v=a['split']==1
    grid=np.unique(a['xy'][(a['split']==0)&a['stable']],axis=0)
    return (a['xy'][m],a['user'][m],a['user'][v],a['eye'][v],a['index'][v],a['ts'][v],grid)


def avg(paths):
    arrays=[dict(np.load(p)) for p in paths]
    return tuple(unit(np.mean([unit(a[k]) for a in arrays],axis=0)) for k in ['val','cal'])


def show(keys):
    a=dict(np.load(OUT/'raw.npz'))
    config=arrays(a)
    v=a['split']==1
    s=a['stable'][v]
    y=target(a['xy'][v][s])
    for key in keys:
        files=[k for s0 in key.split('+') for k in sorted(G.glob(s0+'_*/pred.npz'))]
        if not len(files):continue
        p,c=avg(files)
        for name,x in frame(p,c,*config).items():
            m=evaluate(x[s],y,config[2][s])
            print(key,len(files),name,*(round(r,4) for r in [m['macro'],m['pooled'],*m['per']]))


if __name__=='__main__':
    import sys
    show(sys.argv[1:] or ('dual','align','multi','align+multi'))

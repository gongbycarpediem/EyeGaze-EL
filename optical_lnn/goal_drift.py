"""Per-axis residuals of the fixed CAL locations. No trigger/order input."""
from goal_predict import target,unit,angular,smooth,refine
import numpy as np


def to_px(v):
    return v[:,:2]/np.maximum(v[:,2:],.15)*(400*np.hypot(1920,1080)/1016.)+[960,540]


def axis(v,c,cxy,cu,u,t,tc,weight=.5,scale=80.):
    # Slow drift depends on elapsed time from *own calibration samples*.
    # No time-to-prompt relationship is learned. A global clock shift cancels.
    out=v.copy()
    for user in np.unique(u):
        keep=u==user
        xy=np.unique(cxy[cu==user],axis=0)
        groups=[(cu==user)&(cxy==px).all(1) for px in xy]
        p=unit(np.array([np.median(c[k],axis=0) for k in groups]))
        clocks=np.array([np.median(tc[k]) for k in groups])
        s=target(xy)
        K=lambda x,time:np.exp((x@p.T-1)/.6**2)+weight*np.exp(-abs(time[:,None]-clocks)/60e6)
        y=xy-to_px(p)
        reg=.4*(1+(y/scale)**4+(angular(p,s)[:,None]/15)**6)
        coef=np.stack([np.linalg.solve(K(p,clocks)+np.diag(reg[:,j]),y[:,j]) for j in (0,1)],axis=1)
        out[keep]=target(to_px(v[keep])+K(v[keep],t[keep])@coef)
    return out


def sync(a,cl):
    return a['ts']-np.array([cl[str(u)]['offset_us'] for u in a['user']])*a['eye']


if __name__=='__main__':
    import sys,json
    from goal_score import G,OUT,avg,arrays,evaluate
    a=dict(np.load(OUT/'raw.npz'))
    cfg=arrays(a)
    ts=sync(a,json.loads((G/'clock.json').read_text()))
    v=a['split']==1
    s=a['stable'][v]
    t=a['split']==2
    y=target(a['xy'][v][s])
    grid=target(cfg[-1])
    keys=sys.argv[1:] or ['dual+high+tracking','dual+high+velocity','dual+high+aug+tracking+velocity']
    support=np.load(G/'extended_cal.npz')
    for key in keys:
        paths=[k for term in key.split('+') for k in sorted(G.glob(term+'_*/pred.npz'))]
        sv,sc=avg(paths)
        long=unit(np.mean([unit(support[p.parent.name]) for p in paths],0))
        ca=(cfg[0],cfg[1],cfg[2][s])
        sv=smooth(sv,*cfg[2:-1])[s]
        for name,c in [('short',sc),('long',long)]:
            h=refine(sv,c,*ca)
            g=axis(sv,c,*ca,ts[v][s],ts[t])
            for k,p in [('ray',h),('mix',unit(h+g)),('px',g)]:
                r=evaluate(p,y,ca[2])
                d=evaluate(grid[(p@grid.T).argmax(1)],y,ca[2])
                print(key,name,k,round(r['macro'],3),round(d['macro'],4),np.round(d['per'],3))

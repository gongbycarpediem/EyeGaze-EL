"""Short-window classifier with an explicit upper bound on lookahead."""
from fx_predict import *
from fx_prior import chunks, distance

def local(r,points,m,cost,delay=.24,history=.36):
    out=np.zeros((len(r),2),dtype=int)
    for ix in chunks(m):
        t=m['ts'][ix]
        n=len(t)
        row=np.arange(n)
        a=r[ix]
        price=cost[ix]
        prob=np.exp(-(price-price.min(1,keepdims=True))/3.)
        prob/=prob.sum(1,keepdims=True)
        # Fast motion lowers the reliability of individual viewing directions.
        # Evaluate motion using preceding frames only to respect the delay limit.
        v=np.stack([np.degrees(np.linalg.norm(a-a[np.maximum(0,row-j)],axis=1)) for j in (1,2,3)])
        confidence=1./(1.+v.max(0)**2)
        result=np.zeros_like(prob)
        for step in range(-24,25):
            if step>0 and delay==0:break
            j=np.clip(row+step,0,n-1)
            dt=(t[j]-t)*1e-6
            use=(dt>=-history)&(dt<=delay)&(j==row+step)
            if not use.any():continue
            delta=np.degrees(np.linalg.norm(a-a[j],axis=1))
            weight=confidence[j]*use*np.exp(-(dt/.4)**2-(delta/11.)**2)
            result+=weight[:,None]*prob[j]
        out[ix]=points[result.argmax(1)]
    return out

def buffer(x,points,info):
    m={k:info[k]for k in KEYS}
    r=drift(x,points,*(m[k] for k in KEYS),.5)
    cost=posterior(r,points,m)
    return {f'delay{delay}':local(r,points,m,cost,delay*.001) for delay in (240,480)}

"""Supplementary direct-LNN predictions; aggregate rays before measuring any errors."""
from cc_verify import *

def forecasts(data=None):
    def arr(name,seeds):
        keys=[f'{name}_{s}' for s in seeds]
        if data is None:return np.stack([np.load(DEST/k/'rays.npz')['v'] for k in keys])
        return np.stack([data[k]['v'] for k in keys])
    A=(7201,7202,7203)
    C=(7401,7402,7403)
    old=arr('spectral',(*A,7301,7302,7303))
    ans={'spectral_median':unit(np.median(old,axis=0))}
    for name,step in [('full','region'),('held','restricted')]:
        new=arr(step,C)
        initial=old[:3] if step=='region' else arr('hold',A)
        for kind,allr in [('region',new),('both',np.concatenate([initial,new]))]:
            for label,func in [('avg',np.mean),('med',np.median)]:
                ans[f'{name}_{kind}_{label}']=unit(func(allr,axis=0))
    return ans

def display(pred):
    truth=locked()
    ref=truth['xy']
    ix=truth['ix']
    users=truth['user'][ix]
    keys=dict(np.load(DEST/'cal_keys.npz'))
    unseen=set(map(tuple,config('hold')['withheld']))
    select=np.array([tuple(q) in unseen for q in ref])
    assert select.sum()==2022
    res={}
    for k,p in pred.items():
        official=score(p,keys)
        err=loss(p[ix],ray(ref))
        sub=[float(err[(users==u)&select].mean()) for u in USERS]
        row=dict(all=official,subset=dict(n=2022,users=sub,macro=float(np.mean(sub))))
        res[k]=row
        print(k,round(row['all']['macro'],5),round(row['subset']['macro'],5),flush=True)
    return res

if __name__=='__main__':
    import sys
    if '--write' in sys.argv:
        pred=forecasts()
        np.savez_compressed(DEST/'extra.npz',**pred)
        (DEST/'extra.json').write_text(json.dumps(display(pred),indent=2))
    else:
        check=display(dict(np.load(DEST/'extra.npz')))
        def visit(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:visit(a[k],b[k])
            else:np.testing.assert_allclose(a,b,atol=1.e-9,rtol=0)
        visit(check,config('extra'))

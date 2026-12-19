"""Recalculate all published scores from the compact ray file. NumPy only."""
import numpy as np
from pathlib import Path
import json,hashlib

OUT=Path(__file__).resolve().parent/'from_zero'
ARMS=('sphere','pair','residual')
SEEDS=(6501,6502,6503)


def unit(x):
    x=x.astype(np.float64)
    norms=np.linalg.norm(x,axis=1,keepdims=True)
    assert np.isfinite(x).all() and np.all(norms>0.)
    return x/norms


def angular(p,y):
    p,y=unit(p),unit(y)
    x=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(p,y),axis=1),(p*y).sum(1)))
    alt=np.rad2deg(2*np.arctan2(np.linalg.norm(p-y,axis=1),np.linalg.norm(p+y,axis=1)))
    np.testing.assert_allclose(x,alt,atol=1e-11,rtol=0)
    return x


def all_rays(data):
    v={k[4:]:unit(val) for k,val in data.items() if k.startswith('ray_')}
    for name,group in [(a+'3',(a,)) for a in ARMS]+[('sphere_residual6',('sphere','residual')),('mixed9',ARMS)]:
        v[name]=unit(np.mean([v[f'{a}_{s}'] for a in group for s in SEEDS],axis=0))
    return v


def score(data):
    u=data['user']
    s=data['stable']
    common=data['common']
    assert np.unique(u).tolist()==[2,21,22,23]
    assert not (common&~s).any() and s.sum()==8011 and common.sum()==7585
    assert len(set(zip(u,data['eye'],data['index'])))==len(u)
    assert data['pursuit'].sum()==14382 and not (data['pursuit']&s).any()
    xy=data['xy'].astype(np.float64)
    pitch=40*25.4/(1920**2+1080**2)**.5
    y=unit(np.c_[(xy[:,0]-960)*pitch,(xy[:,1]-540)*pitch,np.full(len(s),400.)])
    np.testing.assert_allclose(y,data['target'],rtol=0,atol=1.e-12)
    out={}
    for name,p in all_rays(data).items():
        e=angular(p,y)
        out[name]={}
        for key,mask in [('stable',s),('common',common),('extra',s&~common),('pursuit',data['pursuit'])]:
            by={}
            for user in np.unique(u[mask]):
                g=e[mask&(u==user)]
                by[str(user)]=dict(n=len(g),mean=float(g.mean()),median=float(np.median(g)),p95=float(np.percentile(g,95)))
            macro=np.mean([r['mean'] for r in by.values()])
            p95=np.mean([r['p95'] for r in by.values()])
            out[name][key]=dict(n=int(mask.sum()),macro=float(macro),pooled=float(e[mask].mean()),
                                macro_p95=float(p95),by_user=by)
        print(name,*(f"{out[name][key]['macro']:.5f}" for key in ('stable','common','extra','pursuit')))
    assert abs(out['previous6']['common']['macro']-4.8487)<.0001
    return out


if __name__=='__main__':
    if (OUT.parent/'manifest.json').exists():
        for k,v in json.loads((OUT.parent/'manifest.json').read_text('utf-8')).items():
            assert hashlib.sha256((OUT.parent/k).read_bytes()).hexdigest()==v,k
    result=score(dict(np.load(OUT/'rays.npz')))
    def compare(x,y):
        if isinstance(x,dict):
            assert x.keys()==y.keys()
            for k in x:compare(x[k],y[k])
        else:assert abs(x-y)<1e-9
    compare(result,json.loads((OUT/'scores.json').read_text('utf-8')))
    print('All scores verified.')

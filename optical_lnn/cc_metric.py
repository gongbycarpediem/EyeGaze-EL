"""Frozen scoring. Read reported continuous rays as-is. No candidate list."""
from pathlib import Path
import hashlib, json
import numpy as np

HERE=Path(__file__).resolve().parent
DEST=HERE/'continuous'
USERS=[2,21,22,23]


def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def unit(p):
    p=np.asarray(p,dtype=np.float64)
    l=np.linalg.norm(p,axis=-1,keepdims=True)
    assert np.isfinite(p).all() and (l>1e-12).all()
    return p/l


def ray(xy):
    return unit(np.c_[(xy.astype(float)-[960,540])*(1016/np.hypot(1920,1080)),np.full(len(xy),400.)])


def loss(pred,gold):
    assert np.asarray(pred).dtype.kind=='f' and pred.shape==gold.shape
    a,b=unit(pred),unit(gold)
    ans=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a,b),axis=1),(a*b).sum(1)))
    alt=np.rad2deg(2*np.arctan2(np.linalg.norm(a-b,axis=1),np.linalg.norm(a+b,axis=1)))
    np.testing.assert_allclose(ans,alt,atol=1e-11,rtol=0)
    return ans


def stats(e,u):
    def detail(x):
        return dict(n=len(x),mean=float(x.mean()),p95=float(np.percentile(x,95)),below1=float((x<1).mean()))
    per={str(i):detail(e[u==i]) for i in USERS}
    assert [r['n'] for r in per.values()]==[247,2589,2588,2587]
    return dict(macro=float(np.mean([r['mean'] for r in per.values()])),users=per,pooled=detail(e))


def locked():
    d=json.loads((DEST/'protocol.json').read_text())
    assert digest(__file__)==d['scorer'] and digest(DEST/'truth.npz')==d['reference']
    return dict(np.load(DEST/'truth.npz'))


def score(p,keys):
    ref=locked()
    for k in ('user','eye','index','ts'):np.testing.assert_array_equal(keys[k],ref[k])
    assert p.shape==(41969,3) and np.all(np.isfinite(p))
    ix=ref['ix']
    return stats(loss(p[ix],ray(ref['xy'])),ref['user'][ix])


def freeze():
    from datetime import datetime,timezone
    DEST.mkdir(exist_ok=True)
    path=HERE/'one_degree/score_keys.npz'
    with np.load(path) as f:
        ix=np.where(f['stable'])[0]
        names={k:f[k] for k in ('user','eye','index','ts')}
        xy=f['xy'][ix]
    assert len(ix)==8011 and len(names['ts'])==41969
    stats(np.zeros(len(ix)),names['user'][ix])
    with (DEST/'truth.npz').open('xb') as f:np.savez_compressed(f,ix=ix,xy=xy,**names)
    with (DEST/'protocol.json').open('x') as f:
        json.dump(dict(time=datetime.now(timezone.utc).isoformat(),scorer=digest(__file__),
           reference=digest(DEST/'truth.npz'),prior_keys=digest(path),train=[1,*range(4,21)],
           validation=USERS,rule='uncensored, continuous, centered 400mm, macro over users'),f,indent=2)
    print('locked',digest(DEST/'protocol.json'))


if __name__=='__main__':freeze()

"""Portable, NumPy-only locked decoder and independent scorer."""
from goal_filter import learn,evidence,hypotheses,target,unit,angular
from pathlib import Path
import numpy as np
import json,hashlib

G=Path(__file__).resolve().parent/'one_degree'
META_FIELDS=('user','eye','index','ts','cal_user','cal_xy','cal_ts','grid')
TAGS=('development','replication','combined')


def infer(meta,models):
    assert set(meta)==set(META_FIELDS)
    # First hypothesis family averages 9 trained models, the second 12.
    # If combined, the family sizes are 18 and 24 respectively.
    a,b=models
    h=np.concatenate([hypotheses(*item,meta) for item in (a,b)])
    # Fixed alternative with NO grid prior, same calibration and no adaptive gate.
    free=unit(h[0]+h[1]+h[6]+h[7])
    gate,gb=evidence(h,meta,temperature=2.)
    z,p=learn(gate,meta,reg=5.,envelope=45.)
    cand=target(meta['grid'])
    snap=lambda x:cand[np.argmax(x@cand.T,axis=1)]
    return dict(raw=b[0],direction=free,simple_nearest=snap(free),
                adaptive_angle=gate,adaptive_nearest=gb,before_snap=z,final=p)


def extract(src,tag):
    def obtain(i,k):
        if tag=='combined':
            return unit((src[f'development_{i}_{k}']+src[f'replication_{i}_{k}'])/2.)
        return unit(src[f'{tag}_{i}_{k}'])
    return [[obtain(i,k) for k in ('v','c','extended')] for i in (0,1)]


def check_blind(meta,models,ref):
    # Evaluate only the first 38% of each stream with arbitrary clock origin
    # and shuffled grid order. Static scoring flags/xy never enter this path.
    keep=np.zeros(len(meta['user']),bool)
    for u in np.unique(meta['user']):
        for j in (0,1):
            ids=np.where((meta['user']==u)&(meta['eye']==j))[0]
            keep[ids[:int(len(ids)*.38)]]=True
    m=dict(meta)
    for k in ('user','eye','index','ts'):m[k]=m[k][keep]
    for k in ('ts','cal_ts'):m[k]=m[k]+7000000000
    m['grid']=m['grid'][np.random.default_rng(77).permutation(len(m['grid']))]
    short=[[v[keep],c,h] for v,c,h in models]
    ans=infer(m,short)
    err={k:float(angular(p,ref[k][keep]).max()) for k,p in ans.items()}
    assert max(err.values())<1e-9 and err['final']==0
    return dict(prefix_frames=int(keep.sum()),max_diffs=err)


def stat(pred,y,user):
    e=angular(pred,y)
    def brief(x):
        return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),p95=float(np.percentile(x,95)),
            below_one=float((x<1.).mean()),hit=int((x<1e-5).sum()))
    by={str(k):brief(e[user==k]) for k in np.unique(user)}
    macro=lambda key:float(np.mean([r[key] for r in by.values()]))
    return dict(macro=macro('mean'),p95=macro('p95'),under_one=macro('below_one'),
                pooled=brief(e),users=by)


def scored(out,meta,keys):
    u=meta['user']
    for k in ('user','eye','index','ts'):
        np.testing.assert_array_equal(meta[k],keys[k])
    s=keys['stable'];mov=keys['moving'];com=keys['common']
    assert s.sum()==8011 and mov.sum()==14382 and com.sum()==7585
    assert not (s&mov).any() and not (com&~s).any()
    y=target(keys['xy'])
    ret={k:stat(v[s],y[s],u[s]) for k,v in out.items()}
    p=out['final']
    ret['common']=stat(p[com],y[com],u[com])
    ret['extra']=stat(p[s&~com],y[s&~com],u[s&~com])
    g=target(meta['grid'])
    pts=meta['grid'][(p[s]@g.T).argmax(1)]
    ret['high_origin']=stat(target(pts+[0,180]),target(keys['xy'][s]+[0,180]),u[s])
    ret['moving']={k:stat(v[mov],y[mov],u[mov]) for k,v in out.items()}
    matches=np.all(pts==keys['xy'][s],axis=1)
    assert matches.sum()==ret['final']['pooled']['hit']
    ret['wrong_n']=int((~matches).sum())
    ret['wrong_mean_deg']=float(angular(p[s],y[s])[~matches].mean())
    prev=keys['previous']
    ret['previous']=stat(prev,y[s],u[s])
    ret['previous_nearest']=stat(g[(prev@g.T).argmax(1)],y[s],u[s])
    return ret


def run(src,check=True,tags=TAGS):
    meta={k:src[k] for k in META_FIELDS}
    preds={};audits={}
    for tag in tags:
        models=extract(src,tag)
        ans=infer(meta,models)
        if check:audits[tag]=check_blind(meta,models,ans)
        preds[tag]=ans
    # Scoring begins AFTER all predictions are fixed.
    keys=dict(np.load(G/'score_keys.npz'))
    result={}
    for tag,ans in preds.items():
        r=scored(ans,meta,keys)
        result[tag]=r
        print(tag,'non-grid',r['direction']['macro'],'pre-snap',r['before_snap']['macro'],
              'closed-set',r['final']['macro'],'frame weighted',r['final']['pooled']['mean'],
              'incorrect',r['wrong_n'],flush=True)
    return result,audits,preds


if __name__=='__main__':
    path=G.parent/'goal_manifest.json'
    if path.exists():
        for k,sha in json.loads(path.read_text()).items():
            assert hashlib.sha256((G.parent/k).read_bytes()).hexdigest()==sha,k
    scored_,audit_,_=run(dict(np.load(G/'input_rays.npz')))
    saved=json.loads((G/'results.json').read_text())
    def verify(a,b):
        if isinstance(a,dict):
            assert a.keys()==b.keys()
            for k in a:verify(a[k],b[k])
        else:assert abs(a-b)<1e-8
    verify(scored_,saved)
    print('Verified all metrics and prefix invariance.')

"""Pack and validate the second locked protocol without neural training."""
from goal_shrink import forecast,ensemble,reference
from goal_verify import G,META_FIELDS,scored,angular,target,stat
from goal_collect import combine,blind_meta
import hashlib,json,sys
import numpy as np

SETS=dict(development=[6601,6602,6603],replication=[6701,6702,6703],third=[6801,6802,6803])


def audit(meta,models,ans):
    mask=np.zeros(len(meta['user']),bool)
    for u in np.unique(meta['user']):
        for j in (0,1):
            ids=np.flatnonzero((meta['user']==u)&(meta['eye']==j))
            mask[ids[:int(.38*len(ids))]]=True
    m=dict(meta)
    for k in ('user','eye','ts','index'):m[k]=m[k][mask]
    for k in ('ts','cal_ts'):m[k]=m[k]+9000000000
    m['grid']=m['grid'][::-1]
    truncated=forecast(m,[[p[mask],cal,extended] for p,cal,extended in models])
    e={k:float(angular(v,ans[k][mask]).max()) for k,v in truncated.items()}
    assert max(e.values())<1e-8 and e['final']==0.
    return dict(max_diff=e,prefix_frames=int(mask.sum()))


def load_sources(pack):
    lock=json.loads((G/'lock2.json').read_text())
    assert lock['third_runs_already_trained']==0
    for k,h in lock['files'].items():assert hashlib.sha256((G.parent/k).read_bytes()).hexdigest()==h
    src=dict(np.load(G/'input_rays.npz'))
    meta={k:src[k] for k in META_FIELDS}
    if pack:np.savez_compressed(G/'third_rays.npz',**combine(meta,SETS['third'],'third'))
    src.update(dict(np.load(G/'third_rays.npz')))
    return src,meta


def main(pack=False,verify=False):
    src,m=load_sources(pack)
    gt=G/'final_results.json'
    raw=None
    if pack or verify:
        b=dict(np.load(G/'blind.npz'))
        meta=blind_meta(b,m['grid'])
        for k in META_FIELDS:np.testing.assert_array_equal(m[k],meta[k])
        raw={}
        for name,seeds in SETS.items():raw.update(combine(meta,seeds,name,b))
    results={}
    tests={}
    stored={}
    for name in (*SETS,'combined','all'):
        models=ensemble(src,name)
        ans=forecast(m,models)
        a=audit(m,models,ans)
        orig=reference(m,models)
        cand=target(m['grid'])
        ans['original_grid']=orig['final']
        ans['simple_nearest']=cand[(ans['direction']@cand.T).argmax(1)]
        if raw is not None:
            fresh=forecast(meta,ensemble(raw,name))
        # External scoring coordinates cannot feed back into the decoder.
        keys=dict(np.load(G/'score_keys.npz'))
        mask=keys['stable']
        if raw is not None:
            a['blind_max_diff']={k:float(angular(v[mask],ans[k][mask]).max()) for k,v in fresh.items()}
            assert a['blind_max_diff']['final']==0
        scores=scored(ans,m,keys)
        print(name,round(scores['direction']['macro'],5),round(scores['before_snap']['macro'],5),
              round(scores['final']['macro'],5),round(scores['final']['pooled']['mean'],5),flush=True)
        results[name]=scores
        tests[name]=a
        stored[name]=m['grid'][(ans['final'][mask]@cand.T).argmax(1)]
    if pack:
        gt.write_text(json.dumps(results,indent=2))
        (G/'final_checks.json').write_text(json.dumps(tests,indent=2))
        np.savez_compressed(G/'final_points.npz',**stored,**{k:keys[k][mask] for k in ('user','eye','ts','index','xy','common')})
    else:
        def comp(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:comp(a[k],b[k])
            else:assert abs(float(a)-b)<1e-8
        comp(results,json.loads(gt.read_text()))
        saved=dict(np.load(G/'final_points.npz'))
        for k,v in stored.items():np.testing.assert_array_equal(v,saved[k])
        print('Second protocol verified.')


if __name__=='__main__':main('--pack' in sys.argv,'--verify-raw' in sys.argv)

"""NumPy-only error decomposition and matched label experiment."""
import json
import numpy as np
from zero_metrics import unit,OUT,all_rays,SEEDS,angular

FOLDER=OUT.parent/'label_test'


def analysis(p,ref,a):
    e=angular(p,ref)
    along=p-(p*ref).sum(-1,keepdims=True)*ref
    log=along*(e/np.maximum(1e-16,np.linalg.norm(along,axis=1)))[:,None]
    # Each burst belongs to one user, one eye and one static target.
    cut=np.r_[True,(np.diff(a['user'])!=0)|(np.diff(a['eye'])!=0)|
              (np.diff(a['ts'])>150000)|np.any(np.diff(a['xy'],axis=0)!=0,axis=1)]
    group=np.cumsum(cut)-1
    n=np.bincount(group)
    mu=np.stack([np.bincount(group,weights=q) for q in log.T],1)[group]/n[group,None]
    bias=(mu**2).sum(-1)
    noise=((log-mu)**2).sum(-1)
    r=np.rad2deg(np.arccos(ref[:,2]))
    by={}
    for u in np.unique(a['user']):
        i=(a['user']==u)
        assert np.abs(((e[i]**2)-bias[i]-noise[i]).mean())<1e-8
        by[str(u)]=dict(mean=float(e[i].mean()),mse=float((e[i]**2).mean()),
                        offset2=float(bias[i].mean()),variation2=float(noise[i].mean()),
                        gt10=float((e[i]>10).mean()),p95=float(np.percentile(e[i],95)))
        for s,j in [('eye0',a['eye']==0),('eye1',a['eye']==1),('inside25',r<25),('outside25',r>=25)]:
            if (i&j).any():by[str(u)][s]=float(e[i&j].mean())
    keys=set.intersection(*(set(d) for d in by.values()))
    macro={k:float(np.mean([d[k] for d in by.values()])) for k in sorted(keys)}
    return dict(by_user=by,macro=macro,groups=len(n))


def main():
    with np.load(OUT/'rays.npz') as z:
        s=z['stable']
        a={k:z[k][s] for k in z.files}
    v=all_rays(a)
    rays={k:v[k] for k in ('previous6','sphere_residual6','geometry','sphere3','residual3')}
    if (FOLDER/'protocol.json').exists():
        with np.load(FOLDER/'keys.npz') as z:
            for k in z.files:np.testing.assert_array_equal(z[k],a[k])
        trials=json.loads((FOLDER/'trials.json').read_text())
        for seed in SEEDS:
            for f in ('initial','batches_and_rng'):
                assert trials[f'proxy_{seed}'][f]==trials[f'screen_{seed}'][f]
        for label in ('proxy','screen'):
            vals=[]
            for seed in SEEDS:
                key=f'{label}_{seed}'
                rays[key]=unit(np.load(FOLDER/f'{key}.npy'))
                vals.append(rays[key])
            rays[label+'3']=unit(np.mean(vals,axis=0))
    results={}
    for name,p in rays.items():
        r=analysis(p,a['target'],a)
        results[name]=r
        print(name,r['groups'],{k:round(q,4) for k,q in r['macro'].items()})
        if name in ('sphere_residual6','screen3','proxy3'):
            print([(k,round(d['mean'],4)) for k,d in r['by_user'].items()])
        if name.startswith(('proxy_','screen_')):
            assert abs(r['macro']['mean']-trials[name]['macro'])<1e-9
    if 'screen3' in results:
        mask=a['common']
        assert mask.sum()==7585
        if not (FOLDER/'auto_common.npy').exists():
            import os
            from zero_data import DATA
            path=os.environ.get('OLD_TARGETS',DATA.parents[1]/'Eye_gaze_v0.9.500/data/targets.npz')
            with np.load(path) as legacy:
                ix=(legacy['split']==1)&np.isfinite(legacy['nominal']).all(1)
                for k,j in [('user','user'),('eye','eye'),('index','index'),('ts','timestamp')]:
                    np.testing.assert_array_equal(a[k][mask],legacy[j][ix])
                np.save(FOLDER/'auto_common.npy',legacy['reference'][ix])
        auto=unit(np.load(FOLDER/'auto_common.npy'))
        users=a['user'][mask]
        targets=a['target'][mask]
        avg=lambda err:float(np.mean([err[users==u].mean() for u in np.unique(users)]))
        cross={k:dict(auto=avg(angular(p[mask],auto)),screen=avg(angular(p[mask],targets)))
               for k,p in rays.items()}
        cross['auto_reference']=dict(auto=0.,screen=avg(angular(auto,targets)))
        (FOLDER/'cross_eval.json').write_text(json.dumps(cross,indent=2))
        print('Common frames / both references',cross)
        path=FOLDER/'analysis.json'
        if path.exists():
            old=json.loads(path.read_text())
            for k in results:
                for v,x in results[k]['macro'].items():assert abs(x-old[k]['macro'][v])<1e-9
        else:path.write_text(json.dumps(results,indent=2))


if __name__=='__main__':main()

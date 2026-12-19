"""Pack anonymous inference inputs separately from the evaluation coordinates."""
from goal_verify import *
from goal_gate import metadata
from zero_metrics import all_rays

EXPERTS=('dual','high','tracking','aug')
SEEDS=dict(development=[6601,6602,6603],replication=[6701,6702,6703])


def save(name,d):
    (G/name).write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8')


def combine(meta,seeds,tag,blind=None):
    out={}
    ext=np.load(G/'extended_cal.npz')
    for idx,arms in enumerate((EXPERTS[:3],EXPERTS)):
        names=[f'{name}_{seed}' for name in arms for seed in seeds]
        vectors=[[],[],[]]
        for key in names:
            if blind is None:
                with np.load(G/key/'pred.npz') as f:v,c=f['val'],f['cal']
            else:v,c=blind[key+'.val'],blind[key+'.cal']
            for bucket,array in zip(vectors,(v,c,ext[key])):
                bucket.append(unit(array))
        for block,arr in zip(['v','c','extended'],vectors):
            out[f'{tag}_{idx}_{block}']=np.mean(arr,axis=0)
    return out


def old_inputs():
    folder=G.parent/'from_zero'
    a=dict(np.load(folder/'raw.npz'))
    meta=metadata(a,json.loads((G/'clock.json').read_text()))
    ix=a['split']==1
    keys={k:meta[k] for k in ['user','eye','index','ts']}
    keys.update(stable=a['stable'][ix],moving=a['pursuit'][ix],xy=a['xy'][ix])
    with np.load(folder/'rays.npz') as z:
        old={k:z[k][z['stable']] for k in z}
    for k in ['user','eye','index','xy']:np.testing.assert_array_equal(keys[k][keys['stable']],old[k])
    common=np.zeros(len(keys['user']),bool)
    common[keys['stable']]=old['common']
    keys['common']=common
    keys['previous']=all_rays(old)['sphere_residual6']
    np.savez_compressed(G/'score_keys.npz',**keys)
    return meta


def blind_meta(blind,grid):
    clocks=json.loads((G/'clock.json').read_text())
    m=dict(grid=grid)
    for pre in ('','cal_'):
        t,e,u=[blind[pre+k] for k in ('ts','eye','user')]
        m[pre+'ts']=t-np.array([clocks[str(k)]['offset_us'] for k in u])*e
        m[pre+'user']=u
    for k in ('index','eye','cal_xy'):m[k]=blind[k]
    return m


def verify_raw():
    src=dict(np.load(G/'input_rays.npz'))
    check=dict(np.load(G/'blind.npz'))
    meta=blind_meta(check,src['grid'])
    for k in META_FIELDS:np.testing.assert_array_equal(src[k],meta[k])
    raw=dict(meta)
    for tag,seeds in SEEDS.items():raw.update(combine(meta,seeds,tag,check))
    result={}
    diff={}
    for tag in TAGS:
        observed=infer(meta,extract(raw,tag))
        official=infer(meta,extract(src,tag))
        diff[tag]={k:angular(v,official[k]) for k,v in observed.items()}
    keep=np.load(G/'score_keys.npz')['stable']
    for tag,v in diff.items():
        item={k:float(x[keep].max()) for k,x in v.items()}
        item['scored_grid_disagreement']=int((v['final'][keep]>.01).sum())
        print(tag,item,flush=True)
        assert item['scored_grid_disagreement']==0
        result[tag]=item
    if not (G/'blind_check.json').exists():save('blind_check.json',result)


def main(test=False):
    meta=old_inputs()
    inp=dict(meta)
    for tag,seeds in SEEDS.items():
        if test and tag!='development':continue
        inp.update(combine(meta,seeds,tag))
    scores,audit,preds=run(inp,tags=('development',) if test else TAGS)
    if test:
        save('preview.json',scores)
        return
    np.savez_compressed(G/'input_rays.npz',**inp)
    save('results.json',scores)
    save('prefix_check.json',audit)
    verify_raw()


if __name__=='__main__':
    import sys
    if '--verify-raw' in sys.argv:verify_raw()
    else:main('--preview' in sys.argv)

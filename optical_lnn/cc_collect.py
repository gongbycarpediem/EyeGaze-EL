"""Separate prediction collection from scoring. No evaluation xy in this file."""
from cc_readout import *

A=(7201,7202,7203)
B=(7301,7302,7303)

def metadata():
    m=dict(np.load(DEST/'cal_keys.npz'),**np.load(DEST/'shift_keys.npz'))
    assert set(m)=={'user','eye','index','ts','motion','cal_user','cal_xy','cal_ts','cal_motion'}
    return m

def base(data=None,test_prefix=False):
    m=metadata()
    def raw(arms,seeds):
        if data is None:return groups(arms,seeds)
        rays=[data[f'{a}_{s}'] for a in arms for s in seeds]
        return [unit(np.mean([r[k] for r in rays],axis=0)) for k in ('v','c')]
    out={}
    for tag,seeds in [('A',A),('B',B),('AB',(*A,*B))]:
        v,c=raw(['speed','stretch'],seeds)
        out[f'base_{tag}']=corrected(v,c,m)
        out[f'spectral_{tag}']=raw(['spectral'],seeds)[0]
    out['spectral_hold']=raw(['hold'],A)[0]
    if test_prefix:
        ix=np.concatenate([ids[:len(ids)//3] for u in VAL for e in (0,1)
             for ids in [np.flatnonzero((m['user']==u)&(m['eye']==e))]])
        partial={k:val if k.startswith('cal_') else val[ix] for k,val in m.items()}
        for k in ('ts','cal_ts'):partial[k]=partial[k]+123456789000
        diff=loss(corrected(v[ix],c,partial),out['base_AB'][ix])
        assert diff.max()<1.e-8
        save(DEST/'prefix.json',dict(stage='continuous calibration and smoothing',frames=len(ix),
                shift_us=123456789000,max_angle=float(diff.max())))
    return out

def readouts(raw):
    out={}
    for tag,seeds in [('A',[8101]),('B',[8201]),('AB',[8101,8201])]:
        out[f'final_{tag}']=unit(np.mean([inference(raw[f'base_{tag}'],'jitter',seed) for seed in seeds],axis=0))
    for name in ('clean','mixed','slow','omit'):
        out[name+'_A']=inference(raw['base_A'],name,8101)
    return out

def pack():
    data=base(test_prefix=True)
    data.update(readouts(data))
    np.savez_compressed(DEST/'predictions.npz',**data)
    weights={}
    for seed in (8101,8201):
        W=torch.load(DEST/f'jitter_{seed}'/'trained.pt',weights_only=True,map_location='cpu')
        weights.update({f'{seed}_{k}':v.numpy() for k,v in W.items()})
    np.savez_compressed(DEST/'mapper.npz',**weights)
    tr=np.load(DEST/'train_preds7201.npz')
    coords=np.unique(tr['pos'][tr['static']],axis=0)
    omitted=coords[np.random.default_rng(817).permutation(len(coords))<len(coords)//4]
    # These diagnostics are only exported AFTER forecasts, never an input.
    save(DEST/'coverage.json',dict(train_xy=coords.tolist(),omitted_from_map=omitted.tolist()))
    print('saved unrounded forecasts',len(data),len(data['final_AB']),flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    pack()

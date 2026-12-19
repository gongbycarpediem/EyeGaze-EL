"""Check the original EBV files against the frozen evaluation and training keys."""
from cc_refine import *
import os

def raw_check():
    D=Path(os.environ.get('EBV_RAW','F:/Programs/Eye_gaze/Eye_gaze_v0.9.499/data'))/'full_training'
    ref=locked()
    info=np.load(DEST/'cal_keys.npz')
    tr=HERE/'from_zero'/'raw.npz'
    train=[1,*range(4,21)]
    data=dict(np.load(tr)) if tr.exists() else None
    rows=[]
    calxy=[]
    counts=[]
    for u in train+USERS:
        count=np.zeros(4,dtype=int)
        pair=[]
        for e in (0,1):
            with np.load(D/f'user{u}_eye{e}.npz') as src:
                t=src['timestamp_us']
                xy=src['screen_col_row']
                mode=src['stimulus']
                cal=src['calibration_fit_window']
                ok=src.get('source_readable',np.ones(len(t),bool))
                role=src['subject_role']
                index=src['index']
                steps=np.r_[0,1+np.flatnonzero((mode[1:]!=mode[:-1])|(xy[1:]!=xy[:-1]).any(1)),len(t)]
                valid=np.zeros(len(t),bool)
                dt=int(np.median(np.diff(t)))
                for a,b in zip(steps,steps[1:]):
                    if mode[a]=='s':
                        valid[a:b]=(t[a:b]>=t[a]+1000000)&(t[a:b]>=t[b-1]+dt-500000)
                np.testing.assert_array_equal(valid,src['stable_nominal_window'])
                expected='train' if u in train else 'validation'
                mask=ok&(role==expected)
                count+=np.array([mask.sum(),(mask&valid).sum(),(mask&(mode=='p')).sum(),(ok&cal).sum()])
                if u in train:
                    if data is not None:
                        k=(data['user']==u)&(data['eye']==e)
                        assert (data['split'][k]==0).all()
                        for key,v in [('ts',t),('index',index),('xy',xy),('stable',valid),('pursuit',mode=='p'),('cal',cal)]:
                            np.testing.assert_array_equal(data[key][k],v[mask])
                else:
                    f=ok&cal
                    assert np.all(role[f]=='cal') and not (mask&f).any()
                    pair.append((xy[f],t[f],t[mask],index[mask],valid[mask],xy[mask]))
        counts.append([u,*count.tolist()])
        if u not in USERS:continue
        def bypoint(item):
            x,t=item[:2]
            return {tuple(q):np.median(t[(x==q).all(1)]) for q in np.unique(x,axis=0)}
        L,R=map(bypoint,pair)
        offset=int(np.median([R[k]-L[k] for k in L.keys()&R.keys()]))
        for j,(cx,ct,ts,i,s,y) in enumerate(pair):
            assert not (set(map(tuple,y[s])) & (L.keys()|R.keys()))
            calxy.append(np.c_[np.full(len(ct),u),ct-j*offset,cx])
            rows.append(np.c_[np.full(len(i),u),np.full(len(i),j),i,ts-j*offset,s,y])
    frames=np.concatenate(rows)
    np.testing.assert_array_equal(frames[:,:4],np.stack([ref[k] for k in ('user','eye','index','ts')],1))
    np.testing.assert_array_equal(np.flatnonzero(frames[:,4]),ref['ix'])
    np.testing.assert_array_equal(frames[ref['ix'],5:],ref['xy'])
    np.testing.assert_array_equal(np.concatenate(calxy),np.c_[info['cal_user'],info['cal_ts'],info['cal_xy']])
    assert np.sum(counts[:18],0)[2:4].tolist()==[51001,82336]
    s=dict(columns=['user','available_frames','settled_static','moving','cal'],train=counts[:18],validation=counts[18:],
           checked_train_cache=data is not None,cal_score_disjoint=True,matched_keys=len(frames),matched_labels=len(ref['xy']))
    print(s,flush=True)
    return s

def original():
    # Read only the two models' unprojected vectors and their CAL outputs.
    orig=np.load(HERE/'one_degree'/'input_rays.npz')
    third=np.load(HERE/'one_degree'/'third_rays.npz')
    m=dict(np.load(DEST/'cal_keys.npz'))
    for k in m:np.testing.assert_array_equal(m[k],orig[k])
    votes=[]
    for i in (0,1):
        avg=lambda key:unit(np.mean([src[f'{tag}_{i}_{key}'] for src,tag in
            [(orig,'development'),(orig,'replication'),(third,'third')]],axis=0))
        x=smooth(avg('v'),*(m[k] for k in ('user','eye','index','ts')))
        args=(x,avg('extended'),m['cal_xy'],m['cal_user'],m['user'])
        votes.extend([refine(*args),axis(*args,m['ts'],m['cal_ts'],.5,90.)])
    out=unit(sum(votes))
    measured=score(out,m)
    print('original continuous',measured)
    previous=json.loads((HERE/'one_degree'/'final_results.json').read_text())['all']['direction']['macro']
    np.testing.assert_allclose(measured['macro'],previous,atol=1e-12,rtol=0)
    np.savez_compressed(DEST/'original.npz',prediction=out)
    return measured

if __name__=='__main__':
    record=raw_check()
    if (HERE/'one_degree'/'input_rays.npz').exists():record['old']=original()
    (DEST/'audit_raw.json').write_text(json.dumps(record,indent=2))

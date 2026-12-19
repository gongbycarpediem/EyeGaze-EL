"""Post-training only. The two old files are never used by the training code."""
import os,json,hashlib
import numpy as np
from zero_data import OUT,DATA,HERE,save,screen,digest
from zero_metrics import unit,ARMS,SEEDS,score


def split_audit(a):
    from zero_train import windows
    t=(a['split']==0)&a['stable']
    v=(a['split']==1)&a['stable']
    k,_,_=windows(a)
    tr_used=np.unique(k[t])
    va_used=np.unique(k[v])
    p=np.load(OUT/'patch.npy',mmap_mode='r')
    patches=lambda ids:{hashlib.sha256(p[j]).digest() for j in ids}
    overlap=len(patches(tr_used)&patches(va_used))
    pos=lambda ids:set(map(tuple,a['xy'][ids]))
    train=pos(t)
    groups={}
    for u in np.unique(a['user'][v]):
        us=a['user']==u
        cal=pos(us&a['cal'])
        ev=pos(us&v)
        assert not (cal&ev)
        groups[str(u)]=dict(n_cal_pos=len(cal),n_scored_pos=len(ev),
                            n_scored_pos_in_other_users_train=len(train&ev),
                            scored_cal_pos_overlap=len(cal&ev))
    save(OUT/'split_audit.json',dict(train_positions=len(train),
        train_window_images=len(tr_used),val_window_images=len(va_used),
        shared_patch_hashes=overlap,validation=groups))


def main():
    a=dict(np.load(OUT/'raw.npz'))
    split_audit(a)
    v=a['split']==1
    keep=(a['stable']|a['pursuit'])[v]
    data={k:a[k][v][keep] for k in ['user','eye','index','ts','stable','xy','pursuit']}
    data['target']=screen(data['xy'])
    data['ray_geometry']=np.load(OUT/'features.npy')[v][keep,:3]
    for arm in ARMS:
        for s in SEEDS:
            tag=f'{arm}_{s}'
            p=OUT/tag
            assert digest(p/'final.pt')==json.loads((p/'complete.json').read_text())['file']
            data['ray_'+tag]=np.load(p/'val.npy')[keep]
    meta=os.environ.get('OLD_TARGETS',DATA.parents[1]/'Eye_gaze_v0.9.500/data/targets.npz')
    prior=os.environ.get('OLD_PAIRED',HERE/'frontier/paired_frames.npz')
    with np.load(meta) as z,np.load(prior) as old:
        i=np.flatnonzero(z['split']==1)
        for key,alias in [('user','user'),('eye','eye'),('index','frame_index')]:
            np.testing.assert_array_equal(a[key][v],z[key][i])
            np.testing.assert_array_equal(a[key][v],old[alias])
        np.testing.assert_array_equal(a['ts'][v],z['timestamp'][i])
        common=np.isfinite(z['nominal'][i]).all(axis=1)
        assert not (common&~a['stable'][v]).any()
        data['common']=common[keep]
        ix=i[keep]
        take=lambda name:z[name][ix].astype(np.float64)
        np.testing.assert_allclose(data['target'][data['common']],take('nominal')[data['common']],atol=1e-7,rtol=0)
        assert (take('sphere_valid')>0).all()
        for out,key in [('previous6','new6_center'),('original6','old6_center')]:
            center=old[key][keep].astype(np.float64)
            q=(center-take('sphere_offset'))*take('sphere_inverse_scale')
            q=q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1.)
            depth=take('sphere_sign')*np.sqrt(np.maximum(1-(q*q).sum(1,keepdims=True),0)+1.e-6)
            data['ray_'+out]=unit(np.einsum('ni,nij->nj',np.c_[q,depth],take('sphere_rotation')))
    save(OUT/'comparison_input.json',dict(targets=digest(meta),paired_frames=digest(prior),
         source_prediction=['new6_center','old6_center'],read_after_all_fits=True))
    scores=score(data)
    for arm in ARMS:
        for s in SEEDS:
            tag=f'{arm}_{s}'
            r=json.loads((OUT/tag/'complete.json').read_text())
            assert abs(r['val']['macro']-scores[tag]['stable']['macro'])<1e-9
    np.savez_compressed(OUT/'rays.npz',**data)
    save(OUT/'scores.json',scores)


if __name__=='__main__':main()

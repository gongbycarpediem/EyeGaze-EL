"""Audit the scoring support and report secondary endpoints, never train on them."""
from verify_six import Data,SOURCE,ROOT,VAL,save,ray64,angle64
from optical_data import TRAIN
import numpy as np
import torch
import json


def support(d):
    from sphere_batch_mapping import calibration_lookup,calibration_fields
    lookup=calibration_lookup()
    old=SOURCE.parent/'Eye_gaze_v0.9.499'
    inventory=json.loads((old/'experiments/full_manifest_inventory.json').read_text(encoding='utf-8-sig'))
    out=dict(raw_27=int(inventory['frames']),test_opened=False,counts={},streams=[])
    for group,users in [('train',TRAIN),('validation',VAL)]:
        totals={}
        for u in users:
            for eye in (0,1):
                rec=lookup[u,eye]
                ix=torch.where((d.y['user']==u)&(d.y['eye']==eye))[0]
                fields=calibration_fields(rec,len(ix))
                assert all(np.array_equal(d.y[k][ix].numpy(),f) for k,f in fields.items())
                with np.load(old/'data/full_training'/f'user{u}_eye{eye}.npz') as z:
                    role=z['subject_role']
                    readable=z.get('source_readable',np.ones(len(role),bool))
                    mask=(role==group)&readable
                    assert len(ix)==mask.sum()
                    assert np.array_equal(z['index'][mask],d.y['index'][ix].numpy())
                    assert np.array_equal(z['timestamp_us'][mask],d.y['timestamp'][ix].numpy())
                    geo=d.y['geometry'][ix,:2].isfinite().all(1).numpy()
                    ok=d.y['reference'][ix].isfinite().all(1).numpy()
                    assert np.array_equal(geo,z['quality_valid'][mask])
                    assert np.array_equal(ok,geo & z['prediction_ready'][mask])
                    if u in VAL:
                        assert not z['calibration_fit_window'][mask].any()
                        if rec.get('sphere') is not None:
                            fit=np.array(rec['sphere_support']['fit_frame_ids'])
                            assert np.all(role[fit]=='cal') and np.all(z['calibration_fit_window'][fit])
                        else:
                            assert np.all(role[z['calibration_fit_window']]=='cal')
                    n=dict(raw=len(role),cal=int((role=='cal').sum()),guard=int((role=='guard').sum()),
                           unreadable=int(((role==group)&~readable).sum()),input=len(ix),
                           geometry=int(geo.sum()),proxy=int(ok.sum()),
                           settled=int(np.isfinite(z['settled_nominal_reference_ray'][mask]).all(1).sum()))
                    assert n['raw']==n['cal']+n['guard']+n['unreadable']+n['input']
                    for k,v in n.items(): totals[k]=totals.get(k,0)+v
                    out['streams'].append(dict(user=u,eye=eye,split=group,spherical=rec['sphere'] is not None,**n))
        out['counts'][group]=totals
    out.update(raw_reserved_by_subtraction=out['raw_27']-sum(x['raw'] for x in out['counts'].values()),
               val_calibration_separate=True,cal_fields_match=True)
    return out


def aggregate(e,m,u):
    assert np.isfinite(e[m]).all()
    vals=[float(e[m&(u==i)].mean()) for i in VAL]
    return dict(n=int(m.sum()),per_user=vals,macro=float(np.mean(vals)),micro=float(e[m].mean()))


def other_scores(d,centers):
    with np.load(SOURCE/'data/targets.npz') as z: nom=z['nominal'][d.va.numpy()]
    v=d.va
    ref=d.y['reference'][v].numpy()
    center=d.y['geometry'][v,:2].numpy()
    gold=ray64(d,center)
    ok=np.isfinite(ref).all(1)
    keep=np.isfinite(nom).all(1)&ok
    extended=np.isfinite(center).all(1)
    added=extended&~ok
    assert [int(m.sum()) for m in (ok,keep,extended,added)]==[39020,7585,39476,456]
    user=d.y['user'][v].numpy()
    out=dict(proxy_to_screen=aggregate(angle64(ref,nom),keep,user),
             screen_counts=[int((keep&(user==u)).sum()) for u in VAL],models={})
    for name,xy in centers.items():
        r=ray64(d,xy)
        g=angle64(r,gold)
        err=angle64(r,ref)
        out['models'][name]=dict(to_screen=aggregate(angle64(r,nom),keep,user),
                   to_proxy_matched=aggregate(err,keep,user),
                   extended=aggregate(g,extended,user),extra_only=aggregate(g,added,user),
                   old_support_mapped64=aggregate(g,ok,user))
    return out


if __name__=='__main__':
    torch.set_num_threads(2)
    d=Data(SOURCE.resolve())
    s=support(d)
    print(s['counts'])
    s['old']=other_scores(d,dict(old6=np.load(ROOT/'six_centers.npz')['centers'].mean(0,dtype=np.float64)))
    print(s['old'])
    save(ROOT/'support.json',s)

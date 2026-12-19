"""Audit every completed fit; keep the primary six-member comparison fixed."""
import argparse
from collections import defaultdict
import numpy as np
import torch
from frontier_replay import (setup_replay,verify_one,replay,zero_centers,metrics,SEEDS,digest,
                             ROOT,save,load,VAL,TRAIN,SOURCE)
from score_support import other_scores
from fixed_epochs import FIXED,NEW
from audit_liquid import summarize


def check_fixed(gpu,views,base,name,seed):
    d=gpu.d
    path=FIXED/f'{name}_{seed}'
    pro=load(path/'protocol.json')
    info=load(path/'complete.json')
    h=load(path/'history.json')
    assert not pro['test_opened'] and pro['train']==TRAIN and pro['evaluation']==VAL
    assert len(h)==info['epoch']==10 and pro['selection']=='none'
    assert pro['driver']==digest(ROOT.parent/'fixed_epochs.py')
    assert digest(path/'epoch10.pt')==info['weight_hash']
    for n,r in enumerate(h,1):
        assert r['epoch']==n and r['seen']==261663 and r['updates']==512 and 'val' not in r
        assert r['by_user']=={str(u):int(d.counts[u]) for u in TRAIN}
    center=replay(gpu,views,base,name,path/'epoch10.pt')[0]
    with np.load(path/'predictions.npz') as z:
        np.testing.assert_array_equal(center,z['center'])
    assert info['selected']==d.score(center,d.x[d.va,50:])
    return dict(seed=seed,epoch=10,epochs=10,weights_hash=info['weight_hash'],val=info['selected']),center


def mean(ps):return torch.stack(ps).mean(0)


@torch.no_grad()
def run(partial=False):
    gpu,views,base=setup_replay()
    d=gpu.d
    plan=load(ROOT/'plan.json') if not partial else dict(history=[],repeat=[])
    arms=plan['history']+plan['repeat']
    centers=zero_centers(gpu,views)
    old=torch.from_numpy(np.load(ROOT/'six_centers.npz')['centers'])
    centers['old6']=old.mean(0)
    rows=defaultdict(list)
    preds=defaultdict(list)
    reflected=defaultdict(list)
    for path in sorted(ROOT.glob('*/complete.json')):
        name=path.parent.name.rsplit('_',1)[0]
        row,single,aug=verify_one(gpu,views,base,path.parent,4 if name in arms else 1)
        rows[name].append(row)
        preds[name].append(single)
        if name in arms: reflected[name].append(aug)
    if not partial:
        for name in arms:
            assert [r['seed'] for r in rows[name]]==list(SEEDS)
            centers[name]=mean(preds[name])
            centers[name+'_x4']=mean(reflected[name])
            for s in NEW:
                row,pred=check_fixed(gpu,views,base,name,s)
                rows[name+'_ep10'].append(row)
                preds[name+'_ep10'].append(pred)
            centers[name+'_ep10']=mean(preds[name+'_ep10'])
        for label,arms2 in [('new6',plan['history']),('repeat6',plan['repeat'])]:
            centers[label]=mean([p for a in arms2 for p in preds[a]])
            centers[label+'_x4']=mean([p for a in arms2 for p in reflected[a]])
            centers[label+'_ep10']=mean([p for a in arms2 for p in preds[a+'_ep10']])
        all_hist=[(r['val']['all_deg'],a,k) for a in plan['history'] for k,r in enumerate(rows[a])]
        _,arm,k=min(all_hist)
        centers['best_single']=preds[arm][k]
        plan['best_single']=f'{arm}_{SEEDS[k]}'
    quality=d.x[d.va,50:]
    out=dict(plan=plan,test_opened=False,arms={},scores={},
             runs=sum(len(r) for r in rows.values()),epochs=sum(r['epochs'] for rr in rows.values() for r in rr),
             saturation_max_px=max(r.get('cache_max_px',0) for rr in rows.values() for r in rr))
    for a,rr in rows.items():
        out['arms'][a]=dict(rows=rr,aggregate=summarize(rr))
    pack={}
    for name,c in centers.items():
        fp32=d.score(c,quality)
        fp64,err=metrics(d,c)
        assert abs(fp32['all_deg']-fp64['all_deg'])<.00002
        out['scores'][name]=dict(fp32=fp32,fp64=fp64)
        print(name,round(fp32['all_deg'],6),round(fp32['high_deg'],6),flush=True)
        if name in ('old6','new6','repeat6','new6_x4','new6_ep10','repeat6_ep10'):
            pack[name+'_deg']=err
            pack[name+'_center']=c.numpy()
    if not partial:
        out['other']=other_scores(d,centers)
        v=d.va
        valid=d.y['reference'][v].isfinite().all(1)
        pack.update(known=valid.numpy(),high=(d.y['motion'][v]>=d.high).numpy(),
                    user=d.y['user'][v].numpy(),eye=d.y['eye'][v].numpy(),legacy=d.legacy.numpy(),
                    emit=(quality.argmax(1)==0).numpy(),frame_index=d.y['index'][v].numpy())
        gain=pack['old6_deg']-pack['new6_deg']
        avg_by_user=[float(np.nanmean(gain[pack['user']==u])) for u in VAL]
        out['improvement']=dict(paired_by_user=avg_by_user,
            leave_one_out=[float(np.delete(avg_by_user,j).mean()) for j in range(4)],
            fraction_improved=[float((gain[(pack['user']==u)&pack['known']]>0).mean()) for u in VAL])
        out['paired_history_minus_repeat']={}
        for n in plan['history']:
            for suffix in ('','_ep10'):
                out['paired_history_minus_repeat'][n+suffix]=[
                    a['val']['all_deg']-b['val']['all_deg']
                    for a,b in zip(rows[n+suffix],rows[n+'_repeat'+suffix])]
        np.savez_compressed(ROOT/'paired_frames.npz',**pack)
    save(ROOT/('interim.json' if partial else 'results.json'),out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    run(p.parse_args().partial)

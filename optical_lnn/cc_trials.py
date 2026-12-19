"""Matched ablations on the frozen population. Training label alignment audit."""
from cc_collect import *
from cc_replay import integrity

def main():
    results={}
    fits=integrity()
    m=metadata()
    for d in sorted(DEST.glob('*_7203/rays.npz')):
        name=d.parent.name[:-5]
        v,c=groups([name],A)
        res={'raw':score(v,m),'with_smoothing_and_calibration':score(corrected(v,c,m),m)}
        results[name]=res
        print(name,[round(v['macro'],4) for v in res.values()],flush=True)
    a=train_data()
    ix=a['stable']|a['pursuit']
    for seed in (7201,7301):
        tr=DEST/f'train_preds{seed}.npz'
        f=np.load(tr)
        for k in ('user','eye','index','static','pos'):
            np.testing.assert_array_equal(f[k],a[{'static':'stable','pos':'xy'}.get(k,k)][ix])
        for key in SOURCES:assert f[key].shape==(133337,3)
        for path in DEST.glob('*/run.json'):
            r=json.loads(path.read_text())
            if r.get('source_seed')==seed:assert r['source']==digest(tr)
    save(DEST/'experiments.json',dict(fits=len(fits),trial_groups=results,
          note='7201-7203. The raw column includes the specified personal calibration in the inputs.',
          both_readout_label_sets_checked=133337))

if __name__=='__main__':main()

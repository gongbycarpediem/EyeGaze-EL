"""Portable arithmetic check of the paired development measurements. NumPy only."""
from pathlib import Path
import json
import numpy as np


def check(root):
    results=json.loads((root/'results.json').read_text())
    groups=(2,21,22,23)
    with np.load(root/'paired_frames.npz') as f:
        u=f['user']
        valid=f['known']
        assert len(u)==41969 and int(valid.sum())==39020
        assert np.unique(u).tolist()==list(groups)
        assert [int((valid&(u==a)).sum()) for a in groups]==[918,13009,12756,12337]
        print('name | by user | macro | high | legacy | pooled')
        for name in ['old6','new6','repeat6','new6_x4','new6_ep10','repeat6_ep10']:
            err=f[name+'_deg']
            assert np.array_equal(np.isfinite(err),valid)
            assert np.isfinite(f[name+'_center']).all()
            per=[err[(u==i)&valid].mean() for i in groups]
            a=float(np.mean(per))
            high=np.mean([err[(u==i)&f['high']&valid].mean() for i in groups])
            legacy=np.mean([err[(u==i)&f['legacy']&valid].mean() for i in groups])
            pooled=err[valid].mean()
            fp=results['scores'][name]['fp64']
            np.testing.assert_allclose([a,high,legacy,pooled],
                   [fp['all_deg'],fp['high_deg'],fp['legacy_deg'],fp['micro_deg']],rtol=0,atol=1.e-10)
            print(name,np.round(per,4),*[round(t,6) for t in (a,high,legacy,pooled)])


if __name__=='__main__': check(Path(__file__).resolve().parent/'frontier')

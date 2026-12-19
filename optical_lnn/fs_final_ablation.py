"""Evaluate identical weights with event counts set to zero at inference."""
import json
import shutil
import tempfile
from pathlib import Path
import fs_temporal as tracks
from fs_source import RUN, np
from fs_score import Scorer, KEYS

def main():
    tracks.torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as name:
        area = Path(name)
        tracks.RUN = area
        try:
            shutil.copyfile(RUN / 'LNN.npz', area / 'LNN.npz')
            # fs_infer.py verifies ZeroGated using torch.zeros_like on the input tensor.
            shutil.copyfile(RUN / 'ZeroGated.npz', area / 'Gated.npz')
            for seed in (9501, 9502):
                kind = f'Temporal_{seed}'
                shutil.copytree(RUN / kind, area / kind)
            tracks.predict_tracks(True)
            a = dict(np.load(area / 'LNN.npz'))
            b = dict(np.load(area / 'Temporal.npz'))
            for k in KEYS:
                np.testing.assert_array_equal(a[k], b[k])
            a['pred_xy'] = (a['pred_xy'] + b['pred_xy']) / 2
        finally:
            tracks.RUN = RUN
    out = RUN / 'FinalZero.npz'
    if out.exists():
        with np.load(out) as prev:
            for k in a:
                np.testing.assert_allclose(prev[k], a[k], rtol=0, atol=1.e-5)
    else:
        np.savez_compressed(out, **a)
    scorer = Scorer()
    from fs_source import VALID
    ref = scorer.r
    u = ref['user'][ref['label']]
    st = ref['stable'][ref['label']]
    moving = ref['pursuit'][ref['label']]
    groups = {'stable':st, 'moving':moving, 'remaining_static':~(st | moving)}
    result = {}
    for key in ('Final', 'FinalZero'):
        score, _, err = scorer.score(RUN / f'{key}.npz')
        result[key] = score
        parts = {k: float(np.mean([err[g & (u == v)].sum()/np.count_nonzero(u == v)
                                   for v in VALID])) for k, g in groups.items()}
        assert abs(sum(parts.values())-score['full']['macro']) < 1e-12
        score['contributions_to_full'] = parts
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()

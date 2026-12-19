"""Assemble the measured outputs, executable inference and all 24 networks."""
from pathlib import Path
from hashlib import sha256
import zipfile,json

P=Path(__file__).resolve().parent

def make():
    items={}
    with zipfile.ZipFile(P/'LNN_continuous.zip') as src:
        modules=('zero_data zero_cal zero_residual zero_train zero_metrics goal_geometry goal_align '
                 'goal_motion goal_predict goal_drift goal_track goal_replay goal_train cc_ellipse '
                 'cc_affine cc_anchor cc_aug cc_fuse cc_motion cc_noise cc_refine cc_optical cc_relative '
                 'cc_settle cc_stretch cc_train cc_wide cc_metric').split()
        for k in modules:
            name=k+'.py'
            items[name]=src.read(name)
    def add(src):
        name=src.relative_to(P).as_posix()
        items[name]=src.read_bytes()
    for src in P.glob('fx_*.py'):
        if src.name!='fx_bundle.py':add(src)
    for s in ['st_check.py','st_model.py','st_train.py','continuous/protocol.json','continuous/truth.npz',
              'strict/train_labels.npz','strict/protocol.json','LNN_fixation_frames.csv']:
        add(P/s)
    for s in ['precommit.json','pair_lock.json','delay_lock.json','repeat.json','replay.json','results.json','directions.npz','coords.npz']:
        add(P/'fixation'/s)
    for s in ['directions.npz','coords.npz','results.json','replay.json']:
        add(P/'fixation'/'final'/s)
        add(P/'fixation'/'new'/s)
    add(P/'fixation'/'new'/'frames.csv')
    for i in [7201,7202,7203,7301,7302,7303,9301,9302,9303,9401,9402,9403]:
        for arm in ('speed','stretch'):
            folder='continuous' if i<9000 else 'strict'
            for name in ('run.json','start.json','trained.pt'):add(P/folder/f'{arm}_{i}'/name)
    items['README.md']=(P/'fixation'/'review.md').read_bytes()
    hashes={name:sha256(data).hexdigest()for name,data in items.items()}
    items['manifest.json']=json.dumps(hashes,indent=2).encode()
    output=P/'LNN_fixation.zip'
    with zipfile.ZipFile(output,'x',compression=8) as dest:
        for k,f in items.items():dest.writestr(k,f)
    with zipfile.ZipFile(output) as src:
        assert src.testzip() is None
        assert all(sha256(src.read(k)).hexdigest()==h for k,h in hashes.items())
    print(output.stat().st_size,len(hashes))
if __name__=='__main__':make()

"""Create or verify the deliverable without collecting images or optimizer state."""
import json
import hashlib
import argparse
import zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE/'frontier'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check():
    entries=json.loads((HERE/'SHA256.json').read_text())
    for name,sha in entries.items():
        p=(HERE/name).resolve()
        assert p.is_relative_to(HERE) and digest(p)==sha,name
    print(len(entries),'files verified')


def package():
    codes='audit_liquid contour_lnn fit_liquid fit_optical explore_robust explore_native explore_motion explore_symmetry native_crops optical_data temporal_head run_optical_queue liquid_optical verify_six pupil_evidence second_look refine_lnn rim_lnn fusion_lnn frontier_confirm frontier_metrics frontier_replay fixed_epochs score_support check_scores replay_bundle latency_six report_frontier package_frontier'
    files=[HERE/(p+'.py') for p in codes.split()]+[HERE/'LNN_18x4.md',HERE/'REPRODUCE.md']
    names='evidence.json recentered.json rim.json verify_six.json support.json input_checks.json plan.json results.json runs.csv paired_frames.npz six_centers.npz raw_replay.json latency.json latency_compare.json'
    files.extend(ROOT/f for f in names.split())
    directories=[f.parent for f in ROOT.glob('*/complete.json')]
    directories+= [f.parent for f in (ROOT/'epoch10').glob('*/complete.json')]
    assert len(directories)==json.loads((ROOT/'results.json').read_text())['runs']
    for fam,arm in [('motion_runs','reflect4'),('symmetry_runs','plain_reflect4_fixed')]:
        directories.extend(HERE/fam/f'{arm}_{s}' for s in [3407,3408,3409])
    for p in directories:
        files.extend([p/k for k in ['protocol.json','history.json','complete.json']])
        files.append(p/('epoch10.pt' if p.parent.name=='epoch10' else 'best.pt'))
    hashes={p.relative_to(HERE).as_posix():digest(p) for p in sorted(files)}
    assert len(hashes)==len(files)
    dest=HERE/'optical_LNN_18x4.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.writestr('SHA256.json',json.dumps(hashes,indent=2))
        for p in hashes:z.write(HERE/p,p)
    with zipfile.ZipFile(dest) as z:
        for p,sha in hashes.items():assert hashlib.sha256(z.read(p)).hexdigest()==sha,p
    print(dest,dest.stat().st_size,len(hashes),'files validated',digest(dest))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    check() if p.parse_args().check else package()

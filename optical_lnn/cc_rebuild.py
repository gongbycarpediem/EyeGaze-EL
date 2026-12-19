"""Rebuild the study in a NEW directory. Original data are read-only."""
from pathlib import Path
import sys,os,shutil,subprocess,time

def main():
    here=Path(__file__).resolve().parent
    run=Path(sys.argv[1]).expanduser().resolve()
    raw=Path(os.environ['EBV_RAW']).resolve()
    assert (raw/'full_training').is_dir() and (raw/'full_images').is_dir()
    run.mkdir(exist_ok=False)
    for name in ('continuous','from_zero','one_degree'):(run/name).mkdir()
    for src in here.glob('*.py'):shutil.copyfile(src,run/src.name)
    for name in ('protocol.json','truth.npz','original.npz'):
        shutil.copyfile(here/'continuous'/name,run/'continuous'/name)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',EBV_RAW=str(raw))
    def start(op):
        name,*args=op.split()
        return subprocess.Popen([sys.executable,'-B',f'{name}.py',*args],cwd=run,env=env)
    def finish(proc):
        if proc.wait():raise RuntimeError(str(proc.args))
    actions=['zero_data','zero_cal','goal_motion','cc_optical','cc_fuse','cc_stretch','cc_aug','cc_spectrum']
    if '--all' in sys.argv:actions+=['cc_train','cc_affine','cc_anchor','cc_ellipse','cc_motion','cc_relative','cc_wide']
    for op in actions+['cc_refine speed stretch','cc_readout','cc_hold']:finish(start(op))
    rep=start('cc_repeat')
    try:
        while not (run/'continuous'/'repeat_lock.json').is_file():
            if rep.poll() is not None:raise RuntimeError('replication failed')
            time.sleep(1)
        head=start('cc_rehead')
        try:finish(rep)
        except BaseException:
            if head.poll() is None:head.terminate()
            raise
        finish(head)
    finally:
        if rep.poll() is None:rep.terminate()
    for op in ['cc_audit','cc_collect','cc_verify --write','cc_replay','cc_verify',
               'cc_region','cc_extra --write','cc_extra','cc_replay','cc_trials','cc_pixels --write']:finish(start(op))

if __name__=='__main__':main()

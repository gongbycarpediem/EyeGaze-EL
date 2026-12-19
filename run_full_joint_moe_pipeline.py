"""Wait without CUDA for E/J, then run a full paired sparse-capacity experiment."""
from pathlib import Path
from datetime import datetime,timezone
import os,sys,json,time,subprocess,msvcrt

R=Path(__file__).resolve().parent;OUT=R/'experiments/full_joint_moe_pipeline'

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2),encoding='utf-8');tmp.replace(p)
def status(stage,**kw):save(R/'experiments/full_joint_moe_pipeline_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,**kw))
def stop():
    for root in [R,R.parent,R.parent/'Eye_gaze_v0.9.498',R.parent/'Eye_gaze_v0.9.14']:
        for name in ['STOP','STOP.txt','STOP_TRAINING','STOP_TRAINING.txt']:
            if (root/name).exists():raise KeyboardInterrupt(str(root/name))
def run(script,variant,phase,done):
    if done.exists():return
    stop()
    with (OUT/f'{phase}.stdout.log').open('a',encoding='utf-8') as out,(OUT/f'{phase}.stderr.log').open('a',encoding='utf-8') as err:
        p=subprocess.Popen([sys.executable,'-B','-u',str(R/script),'--variant',variant],cwd=R,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        status('running',phase=phase,variant=variant,child_pid=p.pid);rc=p.wait()
    if rc or not done.exists():raise RuntimeError(f'{phase} failed rc={rc}')
def summarize():
    import numpy as np
    results={}
    for name in ['control','moe']:
        root=R/f'experiments/full_joint_moe_{name}';h=read(root/'history.json');done=read(root/'complete.json')
        assert h and all(x['packets_seen']==26931524 and x['queries_seen']==236047 and x['global_mixing']['every_window_exactly_once'] for x in h)
        halves=[x['epoch'] for x in h if x['action']=='rollback_best_and_halve'];assert len(halves)==5 and done['epochs']>=halves[-1]+5
        v=read(R/f'experiments/full_joint_moe_{name}_replay/complete.json')
        results[name]=dict(epochs=done['epochs'],offline_deg=done['best_deg'],reference_deg=v['subject_macro_reference_deg'],
            nominal_deg=float(np.mean([x['nominal_deg'] for x in v['per_user']])),coverage=v['subject_macro_valid_coverage'],
            invalid_outputs=sum(x['invalid_outputs'] for x in v['rows']),MAC=v['logical_counted_MAC'],per_user=v['per_user'],
            train_seconds=done['seconds'],halving_epochs=halves)
    for u in [2,21,22,23]:
        for eye in [0,1]:
            with np.load(R/f'experiments/full_joint_moe_control_replay/user{u}_eye{eye}.npz') as a,np.load(R/f'experiments/full_joint_moe_moe_replay/user{u}_eye{eye}.npz') as b:
                for key in ['frame_index','timestamp_us','role','quality_true','quality_predicted']:assert np.array_equal(a[key],b[key])
                assert np.array_equal(np.isfinite(a['error_reference_deg']),np.isfinite(b['error_reference_deg']))
    save(OUT/'comparison.json',dict(variants=results,reference_change_deg=results['moe']['reference_deg']-results['control']['reference_deg'],
        scope='Latent sparse capacity vs matched continued shared head, full globally mixed TRAIN/full VAL. No physiological label or disease claims.',test_opened=False))
def main():
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'pipeline.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    if (OUT/'complete.json').exists():return
    assert read(R/'experiments/sparse_joint_moe_preflight.json')['passed']
    while not (R/'experiments/full_joint_users_pipeline/complete.json').exists():
        stop();status('waiting_for_joint_EJ_no_CUDA');time.sleep(30)
    stop()
    p=OUT/'selection.json'
    if not p.exists():
        d=read(R/'experiments/full_joint_users_pipeline/comparison.json')['variants'];e,j=d['E'],d['J']
        winner='J' if j['reference_deg']<e['reference_deg'] and j['nominal_deg']<=e['nominal_deg']+.1 else 'E'
        save(p,dict(backbone=winner,selection_rule='Lower full VAL reference angle, J nominal increase <=0.1deg; otherwise E. Rule saved before J outcome.',candidates=d,test_opened=False))
    for variant in ['control','moe']:
        run('train_full_joint_moe.py',variant,variant+'_full_train',R/f'experiments/full_joint_moe_{variant}/complete.json')
        run('replay_full_joint_moe.py',variant,variant+'_full_VAL',R/f'experiments/full_joint_moe_{variant}_replay/complete.json')
    summarize();save(OUT/'complete.json',dict(utc=datetime.now(timezone.utc).isoformat(),full_train=True,full_VAL=True,test_opened=False));status('complete')

if __name__=='__main__':
    try:main()
    except BaseException as ex:status('stopped' if isinstance(ex,KeyboardInterrupt) else 'failed',error=repr(ex));raise

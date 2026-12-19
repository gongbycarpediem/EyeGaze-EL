"""Global mixed-user E/J full convergence, then full per-user VAL comparisons."""
from pathlib import Path
from datetime import datetime,timezone
import os,sys,json,subprocess,msvcrt

R=Path(__file__).resolve().parent;OUT=R/'experiments/full_joint_users_pipeline'


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp')
    t.write_text(json.dumps(d,indent=2),encoding='utf-8');t.replace(p)
def status(stage,**kw):save(R/'experiments/full_joint_users_pipeline_status.json',dict(
    utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,**kw))
def stop():
    for root in [R,R.parent,R.parent/'Eye_gaze_v0.9.498',R.parent/'Eye_gaze_v0.9.14']:
        for n in ['STOP','STOP.txt','STOP_TRAINING','STOP_TRAINING.txt']:
            if (root/n).exists():raise KeyboardInterrupt(str(root/n))
def run(phase,script,variant,done):
    if done.exists():return
    stop()
    with (OUT/f'{phase}.stdout.log').open('a',encoding='utf-8') as out,(OUT/f'{phase}.stderr.log').open('a',encoding='utf-8') as err:
        p=subprocess.Popen([sys.executable,'-B','-u',str(R/script),'--variant',variant],cwd=R,
            stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        status('running',phase=phase,variant=variant,child_pid=p.pid);rc=p.wait()
    if rc or not done.exists():raise RuntimeError(f'{phase} failed rc={rc}')
def summarize():
    import numpy as np
    results={}
    for name in ['E','J']:
        root=R/f'experiments/full_real_hybrid_{name}_joint_users'
        done=read(root/'complete.json');history=read(root/'history.json')
        assert all(h['packets_seen']==26931524 and h['queries_seen']==236047 and h['global_mixing']['every_window_exactly_once'] for h in history)
        halve=[h['epoch'] for h in history if h['action']=='rollback_best_and_halve']
        assert len(halve)==5 and done['epochs']>=halve[-1]+5
        v=read(R/f'experiments/full_quality_{name}_joint_users_replay/complete.json')
        results[name]=dict(epochs=done['epochs'],offline_deg=done['best_deg'],reference_deg=v['subject_macro_reference_deg'],
            nominal_deg=float(np.mean([x['nominal_deg'] for x in v['per_user']])),coverage=v['subject_macro_valid_coverage'],
            invalid_outputs=sum(x['invalid_outputs'] for x in v['rows']),MAC=v['logical_counted_MAC'],per_user=v['per_user'],
            full_shared_model_joint_training=True,halving_epochs=halve)
    for u in [2,21,22,23]:
        for eye in [0,1]:
            with np.load(R/f'experiments/full_quality_E_joint_users_replay/user{u}_eye{eye}.npz') as e,np.load(R/f'experiments/full_quality_J_joint_users_replay/user{u}_eye{eye}.npz') as j:
                for key in ['frame_index','timestamp_us','role','quality_true','quality_predicted']:
                    assert np.array_equal(e[key],j[key])
                assert np.array_equal(np.isfinite(e['error_reference_deg']),np.isfinite(j['error_reference_deg']))
    save(OUT/'comparison.json',dict(utc=datetime.now(timezone.utc).isoformat(),variants=results,
        reference_change_deg=results['J']['reference_deg']-results['E']['reference_deg'],
        training='All18TRAINusers pooled and globally shuffled into mixed-user batches, single shared model/optimizer per variant. Full rawN16 SNN convergence, unchanged globally trained CNNs. Evaluations per user only.',test_opened=False))
def main():
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'pipeline.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    if (OUT/'complete.json').exists():return
    assert read(R/'experiments/joint_users_preflight.json')['passed']
    for name in ['E','J']:
        run(name+'_full_SNN','train_full_hybrid_joint_users.py',name,R/f'experiments/full_real_hybrid_{name}_joint_users/complete.json')
        run(name+'_full_VAL','replay_quality_joint_users.py',name,R/f'experiments/full_quality_{name}_joint_users_replay/complete.json')
    summarize();save(OUT/'complete.json',dict(utc=datetime.now(timezone.utc).isoformat(),full_joint_training=True,full_VAL=True,test_opened=False));status('complete')
if __name__=='__main__':
    try:main()
    except BaseException as ex:status('stopped' if isinstance(ex,KeyboardInterrupt) else 'failed',error=repr(ex));raise

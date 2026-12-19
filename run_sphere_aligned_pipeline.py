"""Full all-user K CNN -> every N16 packet -> pooled SNN -> per-user VAL."""
from pathlib import Path
from datetime import datetime,timezone
import os,sys,json,time,hashlib,subprocess,msvcrt
R=Path(__file__).resolve().parent;OUT=R/'experiments/full_sphere_aligned_pipeline'

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2),encoding='utf-8');tmp.replace(p)
def status(stage,**kw):save(R/'experiments/full_sphere_aligned_pipeline_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,**kw))
def stop():
    for root in (R,R.parent,R.parent/'Eye_gaze_v0.9.498',R.parent/'Eye_gaze_v0.9.14'):
        for name in ('STOP','STOP.txt','STOP_TRAINING','STOP_TRAINING.txt'):
            if (root/name).exists():raise KeyboardInterrupt(str(root/name))

def run(phase,script,done,args=()):
    if done.exists():return
    while True:
        stop();free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
        if free>=6144:break
        status('waiting_memory_no_CUDA',phase=phase,free_MiB=free);time.sleep(30)
    with (OUT/f'{phase}.stdout.log').open('a',encoding='utf-8') as out,(OUT/f'{phase}.stderr.log').open('a',encoding='utf-8') as err:
        p=subprocess.Popen([sys.executable,'-B','-u',str(R/script),*args],cwd=R,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        status('running',phase=phase,child_pid=p.pid);rc=p.wait()
    if rc or not done.exists():raise RuntimeError(f'{phase} failed rc={rc}')

def summarize():
    import numpy as np
    cnn=read(R/'experiments/full_real_anchor_K_sphere_aligned/history.json')
    snn=read(R/'experiments/full_real_hybrid_K_joint_users/history.json')
    for history,field,count in [(cnn[1:],'frames_seen',261663),(snn,'packets_seen',26931524)]:
        assert all(x[field]==count for x in history)
        halves=[x['epoch'] for x in history if x['action']=='rollback_best_and_halve']
        assert len(halves)==5 and history[-1]['epoch']>=halves[-1]+5
    assert all(x['queries_seen']==236047 and x['global_mixing']['every_window_exactly_once'] for x in snn)
    results={}
    for variant in ('E','K'):
        v=read(R/f'experiments/full_quality_{variant}_joint_users_replay/complete.json')
        results[variant]=dict(reference_deg=v['subject_macro_reference_deg'],nominal_deg=float(np.mean([x['nominal_deg'] for x in v['per_user']])),
            coverage=v['subject_macro_valid_coverage'],invalid_outputs=sum(x['invalid_outputs'] for x in v['rows']),
            MAC=v['logical_counted_MAC'],per_user=v['per_user'],recovery_failed=sum(x['recovery_failed_valid_runs'] for x in v['rows']))
    for u in [2,21,22,23]:
        for eye in [0,1]:
            with np.load(R/f'experiments/full_quality_E_joint_users_replay/user{u}_eye{eye}.npz') as e,np.load(R/f'experiments/full_quality_K_joint_users_replay/user{u}_eye{eye}.npz') as k:
                for name in ('frame_index','timestamp_us','role','quality_true','quality_predicted'):assert np.array_equal(e[name],k[name])
                assert np.array_equal(np.isfinite(e['error_reference_deg']),np.isfinite(k['error_reference_deg']))
    save(OUT/'comparison.json',dict(variants=results,reference_change_deg=results['K']['reference_deg']-results['E']['reference_deg'],
        cnn_epochs=cnn[-1]['epoch'],snn_epochs=snn[-1]['epoch'],same_support=True,test_opened=False,
        scope='Warm E CNN with aligned sphere loss and selection; new whole-data event cache and fresh full mixed SNN. Architecture/CAL/learned gate unchanged.'))

def main():
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'pipeline.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    if (OUT/'complete.json').exists():return
    stop();preflight=read(R/'experiments/sphere_aligned_preflight.json');assert preflight['passed']
    for name,sha in preflight['source_sha256'].items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==sha
    assert (R/'experiments/full_joint_moe_pipeline/complete.json').exists()
    run('full_CNN','train_full_context_sphere_aligned.py',R/'experiments/full_real_anchor_K_sphere_aligned/complete.json')
    run('all_N16_cache','prepare_sphere_aligned_cache.py',R/'experiments/full_real_hybrid_K_joint_users/cache_complete.json')
    run('full_mixed_SNN','train_full_hybrid_sphere_aligned.py',R/'experiments/full_real_hybrid_K_joint_users/complete.json',('--variant','K'))
    run('full_VAL','replay_sphere_aligned.py',R/'experiments/full_quality_K_joint_users_replay/complete.json')
    summarize();save(OUT/'complete.json',dict(utc=datetime.now(timezone.utc).isoformat(),full_CNN=True,full_SNN=True,full_VAL=True,test_opened=False));status('complete')

if __name__=='__main__':
    try:main()
    except BaseException as ex:status('stopped' if isinstance(ex,KeyboardInterrupt) else 'failed',error=repr(ex));raise

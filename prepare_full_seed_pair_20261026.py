from pathlib import Path
from datetime import datetime, timezone
import json, ast, hashlib

R = Path('F:/Programs/Eye_gaze/Eye_gaze_v0.9.499')

def write(name, text):
    path = R / name
    assert not path.exists(), f'Already exists: {path}'
    if path.suffix == '.py':
        ast.parse(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')

def replace(text, old, new, expected=1):
    assert text.count(old) == expected, (old, text.count(old))
    return text.replace(old, new)

sources = {}
for variant, source, output, status in [
    ('C', 'train_full_hybrid_sphere', 'full_real_hybrid_C_sphere', 'full_hybrid_sphere_status'),
    ('E', 'train_full_hybrid_context_warm', 'full_real_hybrid_E_context_warm', 'full_hybrid_context_warm_status'),
]:
    text = (R / f'{source}.py').read_text(encoding='utf-8')
    text = replace(text, output, output + '_seed4307')
    text = replace(text, status, status + '_seed4307')
    text = replace(text, 'torch.manual_seed(3407)', 'torch.manual_seed(4307)')
    text = replace(text, 'np.random.default_rng(3407)', 'np.random.default_rng(4307)')
    text = replace(text, "save(OUT/'protocol.json',dict(phase=", "save(OUT/'protocol.json',dict(seed=4307,matched_pair='C_vs_E_sphere_full_seed4307',phase=")
    text = text.replace('same sphere calibration/architecture/seed', 'same sphere calibration/architecture; SNN seed4307')
    text = text.replace('frozen CNN, same A architecture and seed', 'frozen CNN, same A architecture; SNN seed4307')
    text = text.replace("next='compare frozen A and trained C under identical map on all VAL; do not reopen TEST'", "next='matched second-seed C/E whole VAL learned-gate comparison; TEST remains sealed'")
    dest = source + '_seed4307.py'
    write(dest, text)
    sources[variant] = dict(source=dest, sha256=hashlib.sha256(text.encode()).hexdigest(), output=output + '_seed4307')

for source, hy, prefix in [
    ('replay_quality_sphere', 'train_full_hybrid_sphere', 'full_quality_C_sphere_replay'),
    ('replay_quality_context_warm', 'train_full_hybrid_context_warm', 'full_quality_C_context_warm_replay'),
    ('replay_quality_aligned_warm', 'train_full_hybrid_context_warm', 'full_quality_E_aligned_'),
]:
    text = (R / f'{source}.py').read_text(encoding='utf-8')
    text = replace(text, f'import {hy} as hy', f'import {hy}_seed4307 as hy')
    if source.endswith('aligned_warm'):
        # Preserve the trained gate and its cache; only replay outputs/status change.
        text = replace(text, "OUT=R/f'experiments/full_quality_E_aligned_{MODE}_replay'", "OUT=R/f'experiments/full_quality_E_aligned_{MODE}_replay_seed4307'")
        text = replace(text, "full_quality_E_aligned_{MODE}_replay_status.json", "full_quality_E_aligned_{MODE}_replay_seed4307_status.json")
    else:
        text = replace(text, f"OUT=R/'experiments/{prefix}'", f"OUT=R/'experiments/{prefix}_seed4307'")
        text = replace(text, f'{prefix}_status.json', f'{prefix}_seed4307_status.json')
    write(source + '_seed4307.py', text)

summary = '''"""Full C/E matched SNN second-seed result aggregation; no TEST access."""
from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
R=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def main():
    results={}
    for seed,suffix in [(3407,''),(4307,'_seed4307')]:
        rows={}
        for variant,train_dir,replay_dir in [('C','full_real_hybrid_C_sphere','full_quality_C_sphere_replay'),('E','full_real_hybrid_E_context_warm','full_quality_C_context_warm_replay')]:
            tr=read(R/f'experiments/{train_dir}{suffix}/complete.json')
            protocol=read(R/f'experiments/{train_dir}{suffix}/protocol.json')
            history=read(R/f'experiments/{train_dir}{suffix}/history.json')
            best=min(history,key=lambda h:h['validation']['subject_macro_deg'])
            assert tr['whole_recordings'] and tr['train_packets_per_epoch']==26931524
            assert protocol['caps'] is None and protocol['epoch_cap'] is None
            assert all(h['packets_seen']==26931524 and h['queries_seen']==236047 for h in history)
            rp=read(R/f'experiments/{replay_dir}{suffix}/complete.json')
            rows[variant]=dict(epochs=tr['epochs'],best_epoch=best['epoch'],offline_reference_deg=tr['best_deg'],high_motion_proxy_macro_deg=float(np.mean([u['high_motion_proxy_deg'] for u in best['validation']['per_user']])),closed_loop_reference_deg=rp['subject_macro_reference_deg'],nominal_deg=float(np.mean([u['nominal_deg'] for u in rp['per_user']])),coverage=rp['subject_macro_valid_coverage'],invalid_outputs=sum(u['invalid_outputs'] for u in rp['rows']),invalid_frames=sum(u['invalid_frames'] for u in rp['rows']),logical_MAC=rp['logical_counted_MAC'],full_training_seconds=tr['seconds'],per_user=rp['per_user'])
        # Same learned gate, crop source, and accepted sample support for the pair.
        for u in [2,21,22,23]:
            for eye in [0,1]:
                with np.load(R/f'experiments/full_quality_C_sphere_replay{suffix}/user{u}_eye{eye}.npz') as a,np.load(R/f'experiments/full_quality_C_context_warm_replay{suffix}/user{u}_eye{eye}.npz') as b:
                    for k in ['frame_index','timestamp_us','role','quality_true','quality_predicted']:assert np.array_equal(a[k],b[k])
                    assert np.array_equal(np.isfinite(a['error_reference_deg']),np.isfinite(b['error_reference_deg']))
        rows['E_minus_C_reference_deg']=rows['E']['closed_loop_reference_deg']-rows['C']['closed_loop_reference_deg']
        rows['E_minus_C_nominal_deg']=rows['E']['nominal_deg']-rows['C']['nominal_deg']
        aligned=read(R/f'experiments/full_quality_E_aligned_best_replay{suffix}/complete.json')
        rows['E_shared_CNN']=dict(reference_deg=aligned['subject_macro_reference_deg'],nominal_deg=float(np.mean([u['nominal_deg'] for u in aligned['per_user']])),coverage=aligned['subject_macro_valid_coverage'],invalid_outputs=sum(u['invalid_outputs'] for u in aligned['rows']),logical_MAC=aligned['logical_counted_MAC'])
        results[str(seed)]=rows
    report=dict(utc=datetime.now(timezone.utc).isoformat(),results=results,test_opened=False,scope='Both seeds retrain full SNN with frozen completed CNNs, full TRAIN18users and VAL4users. This measures SNN-seed stability, not independently retrained CNNs. Reference teacher-pupil and nominal-screen angles are separate. Shared-CNN variant changes rejection support; coverage and invalid outputs reported.')
    out=R/'experiments/full_CE_seed4307_pipeline/comparison.json';out.write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({s:{k:v[k] for k in ['E_minus_C_reference_deg','E_minus_C_nominal_deg']} for s,v in results.items()}),flush=True)
if __name__=='__main__':main()
'''
write('summarize_full_CE_seeds.py', summary)

pipeline = '''"""Full C/E SNN second-seed convergence and whole-VAL replays, serial."""
from pathlib import Path
from datetime import datetime,timezone
import os,sys,time,json,subprocess,msvcrt
R=Path(__file__).resolve().parent;OUT=R/'experiments/full_CE_seed4307_pipeline'
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2),encoding='utf-8');t.replace(p)
def status(stage,**kw):save(R/'experiments/full_CE_seed4307_pipeline_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,**kw))
def stop():
    for root in [R,R.parent,R.parent/'Eye_gaze_v0.9.498',R.parent/'Eye_gaze_v0.9.14']:
        for name in ['STOP','STOP.txt','STOP_TRAINING','STOP_TRAINING.txt']:
            if (root/name).exists():raise KeyboardInterrupt(str(root/name))
def run(phase,script,done,gpu=True):
    if done.exists():return
    if gpu:
        while True:
            stop();free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
            if free>=6144:break
            status('waiting_memory_no_CUDA',phase=phase,free_MiB=free);time.sleep(30)
    stop();env=os.environ.copy();env['ALIGNED_GATE_MODE']='best'
    with (OUT/f'{phase}.stdout.log').open('a',encoding='utf-8') as out,(OUT/f'{phase}.stderr.log').open('a',encoding='utf-8') as err:
        p=subprocess.Popen([sys.executable,'-B','-u',str(R/script)],cwd=R,env=env,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));status('running',phase=phase,child_pid=p.pid);rc=p.wait()
    if rc or not done.exists():raise RuntimeError(f'{phase} failed rc={rc}')
def main():
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'pipeline.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    if (OUT/'complete.json').exists():return
    tasks=[('C_full_SNN','train_full_hybrid_sphere_seed4307.py','full_real_hybrid_C_sphere_seed4307'),('C_full_VAL','replay_quality_sphere_seed4307.py','full_quality_C_sphere_replay_seed4307'),('E_full_SNN','train_full_hybrid_context_warm_seed4307.py','full_real_hybrid_E_context_warm_seed4307'),('E_full_VAL_oldcrop','replay_quality_context_warm_seed4307.py','full_quality_C_context_warm_replay_seed4307'),('E_full_VAL_sharedCNN','replay_quality_aligned_warm_seed4307.py','full_quality_E_aligned_best_replay_seed4307')]
    for phase,script,directory in tasks:run(phase,script,R/f'experiments/{directory}/complete.json')
    run('comparison','summarize_full_CE_seeds.py',OUT/'comparison.json',gpu=False)
    save(OUT/'complete.json',dict(utc=datetime.now(timezone.utc).isoformat(),full_training=True,full_VAL=True,test_opened=False));status('complete')
if __name__=='__main__':
    try:main()
    except BaseException as ex:status('stopped' if isinstance(ex,KeyboardInterrupt) else 'failed',error=repr(ex));raise
'''
write('run_full_CE_seed4307_pipeline.py', pipeline)
plan = dict(utc=datetime.now(timezone.utc).isoformat(),hypothesis='Warm pretrained context CNN yields a small full-data SNN improvement; test whether it persists with a second independently initialized SNN and unchanged CNN checkpoints.',seed=4307,prior_seed=3407,sources=sources,full_train_packets_per_epoch=26931524,queries_per_epoch=236047,train_users=18,val_users=4,full_TRAIN=True,sample_cap=None,epoch_cap=None,patience=5,halvings=5,rollback_best_model_optimizer=True,continue_after_fifth=True,cache_reuse='Full immutable C and E packet caches; distinct CNN checkpoints and full data preserved',sequence='C full convergence -> C whole VAL -> E full convergence -> E oldcrop whole VAL -> E shared-CNN whole VAL -> paired summary',selection='Assess matched-support angles and both seeds before architectural adoption; aligned crop is separate coverage/cost experiment',test_opened=False)
write('experiments/full_CE_seed4307_plan.json', json.dumps(plan,indent=2))
print(json.dumps(dict(created=list(sources.values()),pipeline='run_full_CE_seed4307_pipeline.py')))

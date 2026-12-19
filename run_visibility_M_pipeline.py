"""All-frame temporal visibility vs static adaptation, whole hybrid replay."""
from pathlib import Path
from datetime import datetime,timezone
import os,sys,subprocess,msvcrt
import numpy as np
from prepare_full_training import read,save,stop
R=Path(__file__).resolve().parent;OUT=R/'experiments/full_visibility_M_pipeline'

def status(stage,**kw):save(R/'experiments/full_visibility_M_pipeline_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,**kw))

def run(script,variant,phase,done):
    if done.exists():return
    stop();args=[sys.executable,'-B','-u',str(R/script)]
    if variant:args+=['--variant',variant]
    with (OUT/f'{phase}.stdout.log').open('a',encoding='utf-8') as out,(OUT/f'{phase}.stderr.log').open('a',encoding='utf-8') as err:
        child=subprocess.Popen(args,cwd=R,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        status('running',phase=phase,variant=variant,child_pid=child.pid);rc=child.wait()
    if rc or not done.exists():raise RuntimeError(f'{phase} failed rc={rc}')

def summarize():
    results={};paths={}
    for variant in ['E','static','temporal']:
        path=R/('experiments/full_quality_E_joint_users_replay' if variant=='E' else f'experiments/full_visibility_M_{variant}_replay');paths[variant]=path
        v=read(path/'complete.json')
        results[variant]=dict(reference_deg=v['subject_macro_reference_deg'],nominal_deg=float(np.mean([u['nominal_deg'] for u in v['per_user']])),coverage=v['subject_macro_valid_coverage'],
            invalid_outputs=sum(x['invalid_outputs'] for x in v['rows']),invalid_frames=sum(x['invalid_frames'] for x in v['rows']),
            recovery_failed=sum(x['recovery_failed_valid_runs'] for x in v['rows']),MAC=v['logical_counted_MAC'],per_user=v['per_user'])
        if variant!='E':
            h=read(R/f'experiments/full_visibility_M_{variant}/history.json');done=read(R/f'experiments/full_visibility_M_{variant}/complete.json')
            assert all(x['frames_seen']==261663 for x in h)
            halves=[x['epoch'] for x in h if x['action']=='rollback_best_and_halve'];assert len(halves)==5 and done['epochs']>=halves[-1]+5
            results[variant].update(training=done,halving_epochs=halves)
    common=[]
    for u in [2,21,22,23]:
        sums={v:0. for v in paths};counts=0
        for eye in [0,1]:
            values={}
            for v,p in paths.items():
                with np.load(p/f'user{u}_eye{eye}.npz') as z:values[v]={k:z[k] for k in ['frame_index','timestamp_us','role','error_reference_deg']}
            for v in ['static','temporal']:
                for key in ['frame_index','timestamp_us','role']:assert np.array_equal(values['E'][key],values[v][key])
            mask=np.logical_and.reduce([np.isfinite(v['error_reference_deg']) for v in values.values()]);counts+=int(mask.sum())
            for v in paths:sums[v]+=float(values[v]['error_reference_deg'][mask].sum())
        common.append(dict(user=u,frames=counts,**{v:sums[v]/max(counts,1) for v in paths}))
    e=results['E'];t=results['temporal']
    promising=(t['invalid_outputs']<e['invalid_outputs'] and t['coverage']>=e['coverage']-.02 and
               np.mean([u['temporal'] for u in common])<=np.mean([u['E'] for u in common])+.02)
    save(OUT/'comparison.json',dict(variants=results,common_support_per_user=common,temporal_candidate_passes_predeclared_tradeoff=promising,
        selection_rule='Fewer invalid outputs, macro coverage no more than2percentagepoints belowE, common angle no more than.02deg worse. Full diagnostics retained regardless.',
        next='Measure causal online latency and blink recovery if promising; otherwise retain E and inspect visibility examples/label quality before larger model.',test_opened=False))
    text='全量M时序可见性结果\n'
    for name,v in results.items():text+=f"{name}: 参考角度{v['reference_deg']:.6f}°，名义目标{v['nominal_deg']:.6f}°，覆盖率{v['coverage']:.3%}，无效输出{v['invalid_outputs']}/{v['invalid_frames']}，恢复失败{v['recovery_failed']}，MAC={v['MAC']}。\n"
    text+=f'通过预设精度/覆盖率/无效输出权衡：{promising}\n只训练新可见性头，冻结已全量训练的CNN，全部261663张TRAIN帧参与每一轮。固定N16+SNN+CNN视线主干保留。\n详细共同支持集结果：{OUT/"comparison.json"}\n'
    (R/'reports/全量M时序可见性配对结果.txt').write_text(text,encoding='utf-8')

def main():
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'pipeline.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    if (OUT/'complete.json').exists():return
    run('prepare_visibility_M.py',None,'full_feature_cache',R/'data/full_visibility_M/complete.json')
    assert read(R/'experiments/visibility_M_preflight.json')['passed']
    for variant in ['temporal','static']:
        run('train_visibility_M.py',variant,variant+'_full_train',R/f'experiments/full_visibility_M_{variant}/complete.json')
        run('replay_visibility_M.py',variant,variant+'_full_VAL',R/f'experiments/full_visibility_M_{variant}_replay/complete.json')
    summarize();save(OUT/'complete.json',dict(utc=datetime.now(timezone.utc).isoformat(),full_train=True,full_VAL=True,test_opened=False));status('complete')

if __name__=='__main__':
    try:main()
    except BaseException as ex:status('stopped' if isinstance(ex,KeyboardInterrupt) else 'failed',error=repr(ex));raise

"""Full physiology-routed continuation and matched control, then complete VAL."""
from pathlib import Path
from datetime import datetime,timezone
import os,sys,time,subprocess,msvcrt
import numpy as np
from prepare_full_training import read,save,stop

R=Path(__file__).resolve().parent;OUT=R/'experiments/full_physiology_L_pipeline'

def status(stage,**kw):save(R/'experiments/full_physiology_L_pipeline_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,**kw))

def run(script,variant,phase,done):
    if done.exists():return
    stop()
    with (OUT/f'{phase}.stdout.log').open('a',encoding='utf-8') as out,(OUT/f'{phase}.stderr.log').open('a',encoding='utf-8') as err:
        child=subprocess.Popen([sys.executable,'-B','-u',str(R/script),'--variant',variant],cwd=R,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        status('running',phase=phase,variant=variant,child_pid=child.pid);rc=child.wait()
    if rc or not done.exists():raise RuntimeError(f'{phase} failed rc={rc}')

def summarize():
    results={}
    for variant in ['control','motion']:
        root=R/f'experiments/full_physiology_L_{variant}';h=read(root/'history.json');done=read(root/'complete.json')
        assert all(x['packets_seen']==26931524 and x['queries_seen']==236047 and x['global_mixing']['every_window_exactly_once'] for x in h)
        halves=[x['epoch'] for x in h if x['action']=='rollback_best_and_halve'];assert len(halves)==5 and done['epochs']>=halves[-1]+5
        v=read(R/f'experiments/full_physiology_L_{variant}_replay/complete.json')
        results[variant]=dict(epochs=done['epochs'],offline_deg=done['best_deg'],reference_deg=v['subject_macro_reference_deg'],
            nominal_deg=float(np.mean([x['nominal_deg'] for x in v['per_user']])),coverage=v['subject_macro_valid_coverage'],
            invalid_outputs=sum(x['invalid_outputs'] for x in v['rows']),MAC=v['logical_counted_MAC'],per_user=v['per_user'],
            train_seconds=done['seconds'],router_warmup_seconds=done['router_warmup_seconds'],halving_epochs=halves,
            final_TRAIN_routes=h[-1]['route_counts'],final_motion_proxy_confusion=h[-1]['motion_proxy_confusion'])
    for u in [2,21,22,23]:
        for eye in [0,1]:
            with np.load(R/f'experiments/full_physiology_L_control_replay/user{u}_eye{eye}.npz') as a,np.load(R/f'experiments/full_physiology_L_motion_replay/user{u}_eye{eye}.npz') as b:
                for key in ['frame_index','timestamp_us','role','quality_true','quality_predicted']:assert np.array_equal(a[key],b[key])
                assert np.array_equal(np.isfinite(a['error_reference_deg']),np.isfinite(b['error_reference_deg']))
    c,m=results['control'],results['motion']
    save(OUT/'comparison.json',dict(variants=results,reference_change_deg=m['reference_deg']-c['reference_deg'],same_support=True,
        scope='Full18user joint TRAIN and full4user VAL; soft kinematic supervision, not verified clinical motion labels.',test_opened=False))
    text=f'''全量生理先验MoE配对结果\n共享头：{c['reference_deg']:.6f}°参考 / {c['nominal_deg']:.6f}°名义目标，{c['epochs']}轮。\n运动MoE：{m['reference_deg']:.6f}°参考 / {m['nominal_deg']:.6f}°名义目标，{m['epochs']}轮。\n覆盖率：{c['coverage']:.6%} / {m['coverage']:.6%}。\n差值MoE-共享头：{m['reference_deg']-c['reference_deg']:+.6f}°。\n本次为全部18名TRAIN用户联合训练、4名VAL用户逐一评估；固定N16+SNN+CNN。\n软标签来自TRAIN低频参考角度和时间间隔；推理只读取因果事件、过去CNN、IF状态。眨眼可见性独立处理。\n详细结果：{OUT/'comparison.json'}\n'''
    (R/'reports/全量生理先验MoE_L配对结果.txt').write_text(text,encoding='utf-8')

def main():
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'pipeline.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    if (OUT/'complete.json').exists():return
    assert read(R/'experiments/physiology_L_preflight.json')['passed']
    assert read(R/'data/full_physiology_L/complete.json')['queries']==236047
    for variant in ['motion','control']:
        run('train_full_physiology_moe.py',variant,variant+'_full_train',R/f'experiments/full_physiology_L_{variant}/complete.json')
        run('replay_full_physiology_moe.py',variant,variant+'_full_VAL',R/f'experiments/full_physiology_L_{variant}_replay/complete.json')
    summarize();save(OUT/'complete.json',dict(utc=datetime.now(timezone.utc).isoformat(),full_train=True,full_VAL=True,test_opened=False));status('complete')

if __name__=='__main__':
    try:main()
    except BaseException as ex:status('stopped' if isinstance(ex,KeyboardInterrupt) else 'failed',error=repr(ex));raise

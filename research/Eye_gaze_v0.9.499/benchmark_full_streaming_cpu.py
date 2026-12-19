"""All VAL E/I live causal CPU inference. Models FP32, no precomputed CNN outputs.

Timing includes native-image view access, resizing/cropping, actual neural
inference, rawN16 feature extraction, state/cache maintenance. File opening,
index loading, metrics/calibration scoring and PNG decode are excluded.
This is CPU deployment evidence while unrelated training may share the host;
it does not estimate GPU latency, measured energy, or high-frequency truth.
"""
from pathlib import Path
from datetime import datetime,timezone
import os,time,json,msvcrt
import streaming_eye_tracker as rt
from prepare_full_training import read,save,stop,DT
from replay_quality_search_owner import map_ray
from angular_metrics import error_deg
import numpy as np,torch,cv2
R=Path(__file__).resolve().parent;OUT=R/'experiments/full_streaming_cpu'
def status(stage,**kw):save(R/'experiments/full_streaming_cpu_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,**kw))

def one(entry,meta,mode,models,images,d,ev,end):
    out=OUT/f'{mode}_user{entry["user"]}_eye{entry["eye"]}'
    if out.with_suffix('.json').exists():return read(out.with_suffix('.json'))
    tracker=rt.Tracker(models,mode);n=len(d['index']);role=d['subject_role']=='validation';readable=d.get('source_readable',np.ones(n,bool))
    pred=np.full((n,2),np.nan,np.float32);quality=np.full(n,2,np.int8);latency=np.full(n,np.nan);calls=np.zeros(n,np.int8);packet_counts=np.zeros(n,np.int64);gate_anchor=np.full(n,-1,np.int64);gaze_anchor=np.full(n,-1,np.int64)
    cursor=0;started=time.perf_counter()
    for i,t in enumerate(d['timestamp_us']):
        if i%256==0:stop();status('live_full_VAL',mode=mode,user=entry['user'],eye=entry['eye'],frame=i,frames=n,seconds=time.perf_counter()-started)
        begin=time.perf_counter()
        raw=ev[cursor:int(end[i])];image=images[i] if readable[i] else None
        o=tracker.step(i,int(t),image,raw,str(d['subject_role'][i]),bool(readable[i]));cursor=int(end[i])
        if role[i]:latency[i]=(time.perf_counter()-begin)*1000
        pred[i]=o['prediction'];quality[i]=o['quality'];calls[i]=o['cnn_calls'];packet_counts[i]=o['packets'];gate_anchor[i]=o['gate_anchor'];gaze_anchor[i]=o['gaze_anchor']
    wall=time.perf_counter()-started
    # Reference and labels are consulted only here, after inference has finished.
    rays=map_ray(pred,meta);ref=map_ray(d['geometry_native'][:,:2],meta);good=role&(d['quality_label']==0)&np.isfinite(d['calibrated_pupil_reference_ray']).all(1)&np.isfinite(ref).all(1)
    finite=np.isfinite(rays).all(1)&role;scored=good&finite;err=np.full(n,np.nan);err[scored]=error_deg(rays[scored],ref[scored])
    nom=d['settled_nominal_reference_ray'];keep=finite&np.isfinite(nom).all(1);nomerr=np.full(n,np.nan);nomerr[keep]=error_deg(rays[keep],nom[keep])
    np.savez_compressed(out.with_suffix('.npz'),frame_index=d['index'],timestamp_us=d['timestamp_us'],role=role,quality_true=d['quality_label'],quality_predicted=quality,prediction_center_native=pred,prediction_ray=rays,error_reference_deg=err,nominal_error_deg=nomerr,latency_ms=latency,cnn_calls=calls,packets=packet_counts,gate_anchor=gate_anchor,gaze_anchor=gaze_anchor)
    recover=[];failed=0
    for i in range(1,n):
        if not (role[i] and role[i-1] and d['quality_label'][i]==0 and d['quality_label'][i-1]!=0):continue
        j=i
        while j<n and role[j] and d['quality_label'][j]==0 and not finite[j]:j+=1
        if j<n and role[j] and d['quality_label'][j]==0:recover.append(float((d['timestamp_us'][j]-d['timestamp_us'][i])/1000))
        else:failed+=1
    measured=latency[np.isfinite(latency)]
    r=dict(mode=mode,user=entry['user'],eye=entry['eye'],role_frames=int(role.sum()),source_readable=int((role&readable).sum()),scored=int(scored.sum()),reference_valid=int(good.sum()),reference_error_sum=float(np.nansum(err)),nominal_count=int(keep.sum()),nominal_error_sum=float(np.nansum(nomerr)),invalid_frames=int((role&(d['quality_label']!=0)).sum()),invalid_outputs=int((finite&(d['quality_label']!=0)).sum()),outputs=int(finite.sum()),CNN_calls=tracker.calls,search_CNN_calls=tracker.search_calls,packets=tracker.packets,queries=tracker.queries,MAC=tracker.counted_mac(),timed_seconds=float(measured.sum()/1000),loop_wall_seconds=wall,frame_mean_ms=float(measured.mean()),frame_p50_ms=float(np.median(measured)),frame_p95_ms=float(np.percentile(measured,95)),recovery_delay_ms=recover,recovery_failed_runs=failed,max_CNN_cache_records=2,max_pending_events=15,full_validation_stream=True,test_opened=False)
    save(out.with_suffix('.json'),r);return r

def main():
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'benchmark.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    if (OUT/'complete.json').exists():return
    assert read(R/'experiments/streaming_runtime_preflight.json')['passed'];stop();torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    models=rt.Models('cpu');entries=[e for e in read(R/'experiments/full_training_inventory.json')['entries'] if 'validation' in e['role_counts']]
    assert len(entries)==8
    metas={(m['user'],m['eye']):m for m in read(rt.hy.OUT/'cache_inventory.json')['entries']}
    # TRAIN image warmup only; measured VAL is never discarded as a speed warmup.
    warm=next(e for e in read(R/'experiments/full_training_inventory.json')['entries'] if e['user']==10 and e['eye']==0)
    im=np.load(warm['native_images'],mmap_mode='r')[100];a=models.anchor(im,0,0)
    for _ in range(8):models.classify(im,a);models.anchor(im,0,0)
    rows=[]
    for k,e in enumerate(entries):
        stop();status('loading_stream',user=e['user'],eye=e['eye'],completed=len(rows))
        with np.load(e['index']) as z:d=dict(z)
        images=np.load(e['native_images'],mmap_mode='r');ev=np.memmap(e['raw_event_file'],mode='r',dtype=DT,shape=(e['raw_events'],))
        end=np.searchsorted(ev['t'],d['timestamp_us'],side='right')
        for mode in (['E','I'] if k%2==0 else ['I','E']):rows.append(one(e,metas[(e['user'],e['eye'])],mode,models,images,d,ev,end))
        del images,ev
    summary={}
    for mode in ['E','I']:
        rs=[x for x in rows if x['mode']==mode];users=[]
        for u in [2,21,22,23]:
            es=[x for x in rs if x['user']==u];total=lambda key:sum(x[key] for x in es)
            users.append(dict(user=u,reference_deg=total('reference_error_sum')/max(1,total('scored')),nominal_deg=total('nominal_error_sum')/max(1,total('nominal_count')),coverage=total('scored')/total('reference_valid')))
        summary[mode]=dict(reference_deg=float(np.mean([u['reference_deg'] for u in users])),nominal_deg=float(np.mean([u['nominal_deg'] for u in users])),coverage=float(np.mean([u['coverage'] for u in users])),invalid_outputs=sum(x['invalid_outputs'] for x in rs),recovery_failed_runs=sum(x['recovery_failed_runs'] for x in rs),CNN_calls=sum(x['CNN_calls'] for x in rs),MAC=sum(x['MAC'] for x in rs),timed_seconds=sum(x['timed_seconds'] for x in rs),role_frames=sum(x['role_frames'] for x in rs),per_user=users)
        assert sum(x['source_readable'] for x in rs)==41969
    save(OUT/'complete.json',dict(utc=datetime.now(timezone.utc).isoformat(),variants=summary,rows=rows,CPU_speedup_E_over_I=summary['E']['timed_seconds']/summary['I']['timed_seconds'],CPU_time_reduction_percent=100*(1-summary['I']['timed_seconds']/summary['E']['timed_seconds']),scope='All8VAL streams, actual CPUFP32 models, no precomputed CNN or prediction caches; paired E/I order alternates across eyes; oneCPUthread, shared host with ongoingGPUtraining; includes perframe native-image access/resize/crop/gate/CNN/rawN16 features/SNN/state; excludes file opening/indexloading/PNG decoding and calibration/scoring. Both modes count actual search/terminalCNNcalls. Not isolatedGPUlatency or energy.',test_opened=False));status('complete',streams=8,variants=2)
if __name__=='__main__':
    try:main()
    except BaseException as e:status('stopped' if isinstance(e,KeyboardInterrupt) else 'failed',error=repr(e));raise

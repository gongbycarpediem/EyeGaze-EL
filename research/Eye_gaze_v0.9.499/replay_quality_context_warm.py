"""Whole-VAL learned quality -> NaN/reset -> rawN16 SNN replay.
CNN outputs are precomputed only for replay speed; logical CNN calls are the
union of past gate anchors and gaze refresh anchors, counted separately.
No TEST input, no teacher-quality gating in learned controller.
"""
from pathlib import Path
from datetime import datetime,timezone
import os,time,sys,msvcrt
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R))
import numpy as np,torch
import train_full_hybrid_context_warm as hy
from sphere_calibration import tensor_sphere
from train_full_quality_local import Gate,CACHE as QCACHE,OUT as QOUT
from context_model import Anchor,ANCHOR_MAC
from prepare_full_training import read,save,stop,packet_index,DT
from angular_metrics import calibrate,error_deg
OUT=R/'experiments/full_quality_C_context_warm_replay'


def status(stage,**kw):
    save(R/'experiments/full_quality_C_context_warm_replay_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,**kw))


def map_ray(center,meta):
    if meta.get('sphere') is None:return calibrate(center,meta['calibration'])
    result=np.full((len(center),3),np.nan,np.float32)
    valid=np.isfinite(center).all(1)
    result[valid]=tensor_sphere(torch.from_numpy(center[valid]).float(),meta['sphere']).numpy()
    return result

@torch.inference_mode()
def baseline_predictions(meta,model,n):
    s=hy.Stream(meta);pred=np.full((n,2),np.nan,np.float32)
    for a in range(0,len(s.d['windows']),64):
        end=min(a+64,len(s.d['windows']));batch=s.batch(range(a,end))
        delta,_=model.endpoint(batch['packets'],batch['starts'],batch['ends'],batch['context'],batch['age'])
        qi=np.arange(s.q0[a],s.q0[end]);pred[s.d['frame'][qi]]=(batch['center']+delta).cpu().numpy()
    return pred


@torch.inference_mode()
def replay(entry,cnn,cnn_ck,gate,snn,meta):
    with np.load(entry['index'],allow_pickle=False) as z:d=dict(z)
    n=len(d['index']);role=d['subject_role']=='validation';readable=d.get('source_readable',np.ones(n,bool))
    dest=QCACHE/f"user{entry['user']}_eye{entry['eye']}"
    ids=np.load(dest/'frame_ids.npy');images=np.load(dest/'views.npy',mmap_mode='r');past=np.load(dest/'past_anchor_ids.npy')
    quality=np.full(n,2,np.int64)
    for a in range(0,len(ids),512):
        stop();x=torch.from_numpy(np.array(images[a:a+512])).cuda().float()/255;logits,ratio=gate(x);quality[ids[a:a+len(x)]]=logits.argmax(1).cpu().numpy()
    centers,contexts,radii,_=hy.image_outputs(cnn,entry,cnn_ck)
    ev=np.memmap(entry['raw_event_file'],mode='r',dtype=DT,shape=(entry['raw_events'],))
    accepted=(quality==0)&role&readable
    plan=packet_index(d['timestamp_us'],ev['t'],accepted,d['subject_role'],n=16)
    count=plan['packet_count_since_reset'];pred=np.full((n,2),np.nan,np.float32)
    pieces=[];starts=[];ends=[];frame_ids=[];anchors=[];ages=[];offset=0;window_count=0;packets=0;gaze_calls=[]
    def flush():
        nonlocal pieces,starts,ends,frame_ids,anchors,ages,offset,window_count
        if not pieces:return
        f=torch.from_numpy(np.concatenate(pieces).astype(np.float32)).cuda();st=torch.tensor(starts,device='cuda');en=torch.tensor(ends,device='cuda')
        ai=np.asarray(anchors);ctx=torch.from_numpy(contexts[ai]).cuda();age=torch.tensor(ages,device='cuda')
        delta,_=snn.endpoint(f,st,en,ctx,age);pred[np.asarray(frame_ids)]=centers[ai]+delta.cpu().numpy()
        pieces=[];starts=[];ends=[];frame_ids=[];anchors=[];ages=[];offset=0;window_count=0
    for first,end,raw_start,raw_stop,total,tail in plan['packet_ranges']:
        for a in range(int(first),int(end)-1,4):
            stop();b=min(a+4,int(end)-1);p0=int(count[a]);p1=int(count[b]);number=p1-p0
            if number<=0:continue
            raw=ev[int(raw_start)+p0*16:int(raw_start)+p1*16];assert len(raw)==number*16
            pieces.append(hy.packet_features(raw,centers[a],radii[a]));gaze_calls.append(a)
            for i in range(a+1,b+1):
                q=int(count[i])-p0
                if q>0:
                    starts.append(offset);ends.append(offset+q);frame_ids.append(i);anchors.append(a);ages.append(float((d['timestamp_us'][i]-d['timestamp_us'][a])/1e6))
            offset+=number;window_count+=1;packets+=number
            if window_count==64:flush()
    flush();assert packets==int(plan['packet_ranges'][:,4].sum())
    assert np.isnan(pred[~accepted]).all()
    first=plan['packet_ranges'][:,0];assert np.isnan(pred[first]).all()
    rays=map_ray(pred,meta);ref=map_ray(d['geometry_native'][:,:2],meta);good=(d['quality_label']==0)&np.isfinite(d['calibrated_pupil_reference_ray']).all(1)&np.isfinite(ref).all(1)&role
    finite=np.isfinite(rays).all(1);err=np.full(n,np.nan);ok=good&finite;err[ok]=error_deg(rays[ok],ref[ok])
    nom=d['settled_nominal_reference_ray'];nm=finite&np.isfinite(nom).all(1)&role;nomerr=np.full(n,np.nan);nomerr[nm]=error_deg(rays[nm],nom[nm])
    bp=baseline_predictions(meta,snn,n);br=map_ray(bp,meta);common=ok&np.isfinite(br).all(1)
    baseerr=np.full(n,np.nan);baseerr[common]=error_deg(br[common],ref[common])
    all_role=int(role.sum());mask=role&readable
    confusion=np.bincount(d['quality_label'][mask]*3+quality[mask],minlength=9).reshape(3,3)
    gate_calls=set(int(i) for i in past if i>=0);gaze_calls=set(gaze_calls);union=gate_calls|gaze_calls
    q=int(finite.sum());mac=len(gate_calls)*5876736+len(gaze_calls)*ANCHOR_MAC+packets*512+q*6528+int(mask.sum())*387344
    recover=[];failed=0
    for i in range(1,n):
        if not (role[i] and role[i-1] and d['quality_label'][i]==0 and d['quality_label'][i-1]!=0):continue
        j=i
        while j<n and role[j] and d['quality_label'][j]==0 and not finite[j]:j+=1
        if j<n and role[j] and d['quality_label'][j]==0:recover.append(float((d['timestamp_us'][j]-d['timestamp_us'][i])/1000))
        else:failed+=1
    np.savez_compressed(OUT/f"user{entry['user']}_eye{entry['eye']}.npz",frame_index=d['index'],timestamp_us=d['timestamp_us'],role=role,quality_true=d['quality_label'],quality_predicted=quality,prediction_ray=rays,prediction_center_native=pred,error_reference_deg=err,nominal_error_deg=nomerr,baseline_common_error_deg=baseerr,common=common)
    result=dict(user=entry['user'],eye=entry['eye'],role_frames=all_role,source_readable=int(mask.sum()),reference_valid=int(good.sum()),outputs=q,scored=int(ok.sum()),reference_error_sum=float(np.nansum(err)),common_count=int(common.sum()),common_error_sum=float(err[common].sum()),baseline_common_error_sum=float(baseerr[common].sum()),nominal_count=int(nm.sum()),nominal_error_sum=float(np.nansum(nomerr)),
      invalid_frames=int((role&(d['quality_label']!=0)).sum()),invalid_outputs=int((role&(d['quality_label']!=0)&finite).sum()),blink_frames=int((role&(d['quality_label']==1)).sum()),blink_outputs=int((role&(d['quality_label']==1)&finite).sum()),unknown_frames=int((role&(d['quality_label']==2)).sum()),unknown_outputs=int((role&(d['quality_label']==2)&finite).sum()),quality_confusion=confusion.tolist(),
      recovery_delay_ms=recover,recovery_failed_valid_runs=failed,packets=packets,gate_CNN_calls=len(gate_calls),gaze_CNN_calls=len(gaze_calls),shared_CNN_calls=0,unique_CNN_calls=len(gate_calls)+len(gaze_calls),counted_MAC=mac,fresh_CNN_every_readable_frame_MAC=int(mask.sum())*ANCHOR_MAC,
      checks={'rejected_returns_NaN':True,'first_after_reset_waits_for_N':True,'complete_N16_packet_count':True,'quality_has_no_teacher_input':True})
    save(OUT/f"user{entry['user']}_eye{entry['eye']}.json",result);return result


def main():
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'replay.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    if (OUT/'complete.json').exists():return
    while not (QOUT/'complete.json').exists():stop();status('waiting_for_full_quality_C_convergence');time.sleep(15)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.40);ck=torch.load(hy.A/'best.pt',map_location='cpu',weights_only=False);cnn=Anchor().cuda().eval();cnn.load_state_dict(ck['model'])
    gate=Gate().cuda().eval();gate.load_state_dict(torch.load(QOUT/'best.pt',map_location='cuda',weights_only=False)['model'])
    snn=hy.PacketIF().cuda().eval();snn.load_state_dict(torch.load(hy.OUT/'best.pt',map_location='cuda',weights_only=False)['model'])
    inv=read(hy.OUT/'cache_inventory.json')['entries'];lookup={(v['user'],v['eye']):v for v in inv}
    report=read(R/'experiments/full_training_inventory.json');rows=[];started=time.perf_counter()
    for e in report['entries']:
        if 'validation' not in e['role_counts']:continue
        stop();status('replaying_full_validation_stream',user=e['user'],eye=e['eye'],completed_streams=len(rows))
        rows.append(replay(e,cnn,ck,gate,snn,lookup[(e['user'],e['eye'])]))
    per_user=[]
    for u in sorted({v['user'] for v in rows}):
        items=[v for v in rows if v['user']==u]
        def total(k):return sum(z[k] for z in items)
        def ratio(k,j):return total(k)/max(total(j),1)
        recovery=[x for z in items for x in z['recovery_delay_ms']]
        per_user.append(dict(user=u,reference_deg=ratio('reference_error_sum','scored'),valid_coverage=ratio('scored','reference_valid'),all_frame_output_coverage=ratio('outputs','role_frames'),invalid_output_rate=ratio('invalid_outputs','invalid_frames'),blink_output_rate=ratio('blink_outputs','blink_frames'),unknown_output_rate=ratio('unknown_outputs','unknown_frames'),common_deg=ratio('common_error_sum','common_count'),baseline_on_same_frames_deg=ratio('baseline_common_error_sum','common_count'),scored=total('scored'),valid_frames=total('reference_valid'),nominal_deg=ratio('nominal_error_sum','nominal_count'),recovery_p50_ms=float(np.median(recovery)) if recovery else None,recovery_p90_ms=float(np.percentile(recovery,90)) if recovery else None,recovery_failed_runs=total('recovery_failed_valid_runs')))
    counted=sum(z['counted_MAC'] for z in rows);fresh=sum(z['fresh_CNN_every_readable_frame_MAC'] for z in rows)
    summary=dict(per_user=per_user,subject_macro_reference_deg=float(np.mean([v['reference_deg'] for v in per_user])),subject_macro_valid_coverage=float(np.mean([v['valid_coverage'] for v in per_user])),rows=rows,seconds=time.perf_counter()-started,test_opened=False,source='whole VAL replay, unchanged learned C gate with its A crop CNN + full warm context E CNN / sphere SNN, fixed rawN16, all invalid predictions NaN, reset then waitN',logical_counted_MAC=counted,comparison_fresh_CNN_every_readable_frame_MAC=fresh,logical_MAC_reduction_percent=100*(1-counted/fresh),cost_scope='includes two-view quality gate plus separate old-A crop CNN and new-D gaze CNN; no cross-model cache sharing, SNN current and frame-query readout; excludes feature extraction/nonlinear/state/memory. Offline precomputation runtime is not deployment latency. Angles on accepted valid support must be read with coverage and false-valid rates.')
    save(OUT/'complete.json',summary);status('complete',users=len(per_user),streams=len(rows),valid_coverage=summary['subject_macro_valid_coverage']);print('Whole VAL learned-gate N16 replay complete',flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as ex:status('stopped' if isinstance(ex,KeyboardInterrupt) else 'failed',error=repr(ex));raise

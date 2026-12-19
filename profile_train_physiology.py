"""TRAIN-only physiology observables from EBV teacher proxies and raw event counts.

These are descriptive weak-label statistics, not clinical blink labels or
ground-truth high-frequency trajectories. No thresholds are fit from VAL/TEST.
"""
from pathlib import Path
from datetime import datetime,timezone
import time,os,json
import train_full_anchor
from prepare_full_training import read,save,stop,DT
from replay_quality_search_owner import map_ray
from angular_metrics import error_deg
import numpy as np
import torch

R=Path(__file__).resolve().parent;OUT=R/'experiments/train_physiology_profile'


def stats(values):
    x=np.asarray(values,float);x=x[np.isfinite(x)]
    return dict(n=len(x),median=float(np.median(x)) if len(x) else None,
                p10=float(np.percentile(x,10)) if len(x) else None,
                p90=float(np.percentile(x,90)) if len(x) else None)


def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    entries=[e for e in read(R/'experiments/full_training_inventory.json')['entries'] if 'train' in e['role_counts']]
    metas={(m['user'],m['eye']):m for m in read(R/'experiments/full_real_hybrid_E_context_warm/cache_inventory.json')['entries']}
    rows=[];begun=time.perf_counter()
    for e in entries:
        stop();dest=OUT/f'user{e["user"]}_eye{e["eye"]}.json'
        if dest.exists() and read(dest).get('schema_version')==2:rows.append(read(dest));continue
        with np.load(e['index']) as z:d=dict(z)
        t=d['timestamp_us'].astype(np.int64);role=d['subject_role']=='train';q=d['quality_label'];n=len(t)
        ev=np.memmap(e['raw_event_file'],mode='r',dtype=DT,shape=(e['raw_events'],))
        end=np.searchsorted(ev['t'],t,side='right');del ev
        adjacent=np.zeros(n,bool);adjacent[1:]=role[1:]&role[:-1]&(np.diff(t)>0)&(np.diff(t)<=80000)
        dt=np.r_[np.nan,np.diff(t)/1e6];event_rate=np.r_[np.nan,np.diff(end)]/dt
        rays=map_ray(d['geometry_native'][:,:2],metas[(e['user'],e['eye'])])
        valid=role&(q==0)&np.isfinite(d['calibrated_pupil_reference_ray']).all(1)&np.isfinite(rays).all(1)
        motion_ok=adjacent&valid&np.r_[False,valid[:-1]]
        speed=np.full(n,np.nan);ids=np.flatnonzero(motion_ok)
        speed[ids]=error_deg(rays[ids-1],rays[ids])/dt[ids]
        blink=[];episodes=[];intervals=[];last_offset=None;i=0
        while i<n:
            if not (role[i] and q[i]==1):i+=1;continue
            a=i;i+=1
            while i<n and adjacent[i] and q[i]==1:i+=1
            b=i
            bounded=a>0 and b<n and adjacent[a] and adjacent[b] and q[a-1]==0 and q[b]==0
            if not bounded:last_offset=None;continue
            episode=dict(start_us=int(t[a]),end_us=int(t[b]),duration_ms=float((t[b]-t[a])/1000),
                         observed_frames=b-a,net_before_after_angle_deg=None,bracketing_span_ms=None,prior_IBI_seconds=None)
            # Original angular labels contain exclusion guards around blinks.
            # Bracket with nearest eligible references within 200 ms per side;
            # this measures net change over that whole span, not hidden motion.
            left=a-1;right=b
            while left>0 and not valid[left] and adjacent[left] and t[a]-t[left]<200000:left-=1
            while right<n-1 and not valid[right] and adjacent[right+1] and t[right]-t[b]<200000:right+=1
            if valid[left] and valid[right] and t[a]-t[left]<=200000 and t[right]-t[b]<=200000:
                episode['net_before_after_angle_deg']=float(error_deg(rays[left:left+1],rays[right:right+1])[0])
                episode['bracketing_span_ms']=float((t[right]-t[left])/1000)
            if last_offset is not None and np.all(adjacent[last_offset+1:a+1]) and np.all(q[last_offset:a]==0):
                episode['prior_IBI_seconds']=float((t[a]-t[last_offset])/1e6);intervals.append(episode['prior_IBI_seconds'])
            last_offset=b;episodes.append(episode);blink.append(episode['duration_ms'])
        total_seconds=float(np.nansum(dt[adjacent]))
        rows.append(dict(schema_version=2,user=e['user'],eye=e['eye'],TRAIN_frames=int(role.sum()),observed_seconds=total_seconds,
            bounded_blink_proxy_episodes=len(episodes),bounded_blink_proxy_per_minute=len(episodes)*60/max(total_seconds,1e-9),
            blink_proxy_duration_ms=stats(blink),IBI_seconds=stats(intervals),
            net_angle_across_blink_proxy_deg=stats([x['net_before_after_angle_deg'] for x in episodes if x['net_before_after_angle_deg'] is not None]),
            visible_adjacent_reference_speed_deg_s=stats(speed[motion_ok]),
            frame_event_rate_per_s={str(k):stats(event_rate[adjacent&(q==k)&np.r_[False,q[:-1]==k]]) for k in [0,1,2]},
            quality_counts={str(k):int((role&(q==k)).sum()) for k in [0,1,2]},episodes=episodes,
            scope='OnlyTRAIN; blink_proxy is area/teacher-quality class1, bounded by class0; unknown/boundary-censored bouts not counted. Rates are descriptive detection proxies, not clinical normal ranges. Timing quantized by image timestamps. Angle is CAL teacher-pupil reference and net before/after only.'))
        save(dest,rows[-1]);save(R/'experiments/train_physiology_profile_status.json',dict(
            utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage='profiling_TRAIN_only',streams=len(rows),total=36))
    assert len(rows)==36 and sum(x['TRAIN_frames'] for x in rows)==261663
    aggregate=dict(TRAIN_users=18,TRAIN_streams=36,TRAIN_frames=261663,
        bounded_blink_proxy_episodes=sum(x['bounded_blink_proxy_episodes'] for x in rows),
        blink_proxy_duration_ms=stats([p['duration_ms'] for x in rows for p in x['episodes']]),
            net_angle_across_blink_proxy_deg=stats([p['net_before_after_angle_deg'] for x in rows for p in x['episodes'] if p['net_before_after_angle_deg'] is not None]),
            bracketing_span_ms=stats([p['bracketing_span_ms'] for x in rows for p in x['episodes'] if p['bracketing_span_ms'] is not None]))
    save(OUT/'complete.json',dict(utc=datetime.now(timezone.utc).isoformat(),aggregate=aggregate,rows=rows,
        seconds=time.perf_counter()-begun,VAL_used=False,TEST_used=False,clinical_labels_available=False,
        next='Use distributions to audit blink proxy gaps and propose soft visibility/motion priors; do not turn proxy rates into normal/dry-eye labels.'))
    save(R/'experiments/train_physiology_profile_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage='complete'))
    print(json.dumps(aggregate),flush=True)


if __name__=='__main__':main()

"""Join every EBV frame, frozen quality, CAL-only ray map and exact raw-N ranges.

No image subsampling, no training, and no test-performance evaluation. Runs behind
whole-recording quality preparation and publishes a full54-stream ready marker.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, os, subprocess, sys, time, msvcrt
import numpy as np
from angular_metrics import fit_calibration, calibrate, error_deg

R = Path(__file__).resolve().parent
SOURCE = R.parent/'Eye_gaze_v0.9.498'
OUT = R/'data/full_training'
EXP = R/'experiments'
DT = np.dtype([('p','u1'),('y','<u2'),('x','<u2'),('t','<u4')])


def read(p):
    for attempt in range(4):
        try:return json.loads(Path(p).read_text(encoding='utf-8-sig'))
        except (json.JSONDecodeError,PermissionError):
            if attempt==3:raise
            time.sleep(.05)


def save(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    for retry in range(5):
        try:
            tmp.replace(p)
            return
        except PermissionError:
            if retry == 4: raise
            time.sleep(.1*(retry+1))


def stop():
    for root in (R, R.parent, SOURCE, R.parent/'Eye_gaze_v0.9.14'):
        for name in ('STOP','STOP.txt','STOP_TRAINING','STOP_TRAINING.txt'):
            if (root/name).exists(): raise KeyboardInterrupt(str(root/name))


def status(stage, **kw):
    save(EXP/'training_data_status.json', dict(utc=datetime.now(timezone.utc).isoformat(),
         pid=os.getpid(), stage=stage, training=False, **kw))


def manifest_digest(path):
    digest = hashlib.sha256()
    with np.load(path,allow_pickle=False) as z:
        for key in sorted(z.files):
            a=z[key]
            digest.update(key.encode())
            digest.update(str((a.shape,a.dtype.str)).encode())
            digest.update(a.tobytes())
    return digest.hexdigest()


def packet_index(t, event_t, valid, roles, n=16, max_gap_us=80000):
    """Restart raw-N grouping only after rejection, split change or image gap.

    Each range contains all complete nonoverlapping raw N packets. Frame queries
    use only packets whose final event has arrived. Incomplete tails wait; a new
    image inside a valid segment does not discard the tail or reset packet phase.
    No packets are built over a rejected observation or CAL/evaluation boundary.
    """
    t = np.asarray(t, np.int64)
    end = np.searchsorted(event_t, t, side='right').astype(np.int64)
    count = np.zeros(len(t), np.int64)
    origin = np.full(len(t), -1, np.int64)
    segment = np.full(len(t), -1, np.int32)
    reset = np.ones(len(t), bool)
    ranges = []
    i = 0
    while i < len(t):
        if not valid[i]:
            i += 1
            continue
        j = i+1
        while j < len(t) and valid[j] and roles[j] == roles[j-1] and t[j]-t[j-1] <= max_gap_us:
            j += 1
        a, b = int(end[i]), int(end[j-1])
        count[i:j] = (end[i:j]-a)//n
        origin[i:j] = a
        segment[i:j] = len(ranges)
        reset[i+1:j] = False
        ranges.append([i,j,a,b,(b-a)//n,(b-a)%n])
        i = j
    return dict(event_end_exclusive=end, segment_event_origin=origin,
                packet_count_since_reset=count, segment_id=segment,
                reset_history=reset, prediction_ready=valid & (count>0),
                packet_ranges=np.asarray(ranges,np.int64).reshape(-1,6))


def join_quality(u, eye, manifest):
    d = R/f'data/full_quality/user{u}_eye{eye}'
    meta = read(d/'summary.json')
    image_path = Path(meta['image_cache'])
    image_meta = read(image_path.with_suffix('.chunks.json'))
    n = len(manifest['index'])
    if not (meta['complete'] and meta['image_cache_complete'] and image_meta['complete'] and meta['frames']==n):
        raise ValueError('Incomplete quality/image stream')
    if meta.get('quality_storage_format') == 'structured_npy_v1':
        store=np.load(meta['quality_storage'],mmap_mode='r',allow_pickle=False)
        if len(store)!=n or not store['committed'].all():raise ValueError('Uncommitted quality rows')
        q={k:np.asarray(store[k]) for k in store.dtype.names if k!='committed'}
    else:
        chunks = []
        for a in range(0,n,128):
            p = d/f'chunk_{a:06d}_{min(a+128,n):06d}.npz'
            with np.load(p,allow_pickle=False) as z:
                chunks.append({k:z[k] for k in z.files})
        q = {k:np.concatenate([z[k] for z in chunks]) for k in chunks[0]}
    np.testing.assert_array_equal(q['index'],manifest['index'])
    np.testing.assert_array_equal(q['time_us'],manifest['timestamp_us'])
    if not np.all(q['valid'].astype(int)+q['blink'].astype(int)+q['unknown'].astype(int)==1):
        raise ValueError('Quality classes must partition the stream')
    image = np.load(image_path,mmap_mode='r',allow_pickle=False)
    if image.shape != (n,260,346): raise ValueError('Native image cache mismatch')
    del image
    return q, image_path


def calibration(m,q):
    # Equal weight per target; never fit on evaluation predictions/frames.
    # Train users also use their designated first calibration blocks, then these
    # rows remain in TRAIN. Held users' CAL and guard rows never train the model.
    valid = q['valid'] & np.isfinite(q['geometry']).all(1)
    fit = m['calibration_fit_window'] & valid
    centers, rays, targets, support = [],[],[],[]
    for xy in np.unique(m['screen_col_row'][fit],axis=0):
        ids = np.flatnonzero(fit & (m['screen_col_row']==xy).all(1))
        centers.append(np.median(q['geometry'][ids,:2],axis=0))
        rays.append(m['nominal_screen_ray'][ids[0]])
        targets.append(xy.tolist())
        support.append(ids.tolist())
    if len(centers)<3:
        return None,dict(status='insufficient_CAL_targets',target_count=len(centers),target_coordinates=targets,support=support)
    c=np.asarray(centers); r=np.asarray(rays); model='quadratic'
    try:
        if len(c)<6: raise ValueError('Fewer than six targets')
        cal=fit_calibration(c,r)
    except ValueError:
        # Same designated CAL blocks, no new evaluation data. A supported
        # affine map replaces an underdetermined six-parameter quadratic.
        mean=c.mean(0); scale=np.maximum(c.std(0),1e-3)
        X=np.c_[(c-mean)/scale,np.ones(len(c))]
        w,_,rank,_=np.linalg.lstsq(X,r[:,:2]/r[:,2:],rcond=None)
        if rank<3:return None,dict(status='rank_deficient_CAL',target_count=len(c),support=support)
        weight=np.zeros((6,2));weight[3:]=w
        cal=dict(mean=mean,scale=scale,weight=weight);model='affine'
    residual = error_deg(calibrate(np.asarray(centers),cal),np.asarray(rays))
    return cal,dict(status='fit',model=model,calibration_policy='quadratic with >=6 independent CAL targets, affine with >=3 otherwise; unchanged CAL-only windows',target_count=len(centers),target_coordinates=targets,support=support,
        fit_residual_mean_deg=float(residual.mean()),fit_residual_max_deg=float(residual.max()),
        residual_scope='CAL fit diagnostics only; not held-out model accuracy',
        mean=cal['mean'].tolist(),scale=cal['scale'].tolist(),weight=cal['weight'].tolist())


def prepare_stream(entry):
    OUT.mkdir(parents=True, exist_ok=True)
    u,eye = entry['user'],entry['eye']
    with np.load(entry['index'],allow_pickle=False) as z: m = {k:z[k] for k in z.files}
    q,image_path = join_quality(u,eye,m)
    event_path = SOURCE/f'data/raw/user{u}/{eye}/events.aerdat'
    ev = np.memmap(event_path,mode='r',dtype=DT,shape=(event_path.stat().st_size//9,))
    # Once per full stream: check raw validity and monotonicity, including chunk boundaries.
    previous = None
    for a in range(0,len(ev),1000000):
        stop(); v=ev[a:a+1000000]; ts=v['t'].astype(np.int64)
        if np.any(v['x']>=346) or np.any(v['y']>=260) or np.any(v['p']>1): raise ValueError('Bad raw event')
        if np.any(np.diff(ts)<0) or (previous is not None and ts[0]<previous): raise ValueError('Raw event time reversal')
        previous=int(ts[-1])
    valid = q['valid'] & np.isfinite(q['geometry']).all(1)
    pi = packet_index(m['timestamp_us'],ev['t'],valid,m['subject_role'])
    cal,cal_meta = calibration(m,q)
    ref = np.full((len(valid),3),np.nan,np.float32)
    if cal is not None: ref[valid]=calibrate(q['geometry'][valid,:2],cal)
    geometry = q['geometry'].astype(np.float32).copy(); geometry[~valid]=np.nan
    nominal=m['nominal_screen_ray'].copy()
    nominal[~(valid & m['stable_nominal_window'])]=np.nan
    ready=pi['prediction_ready']
    angle_ref=ref.copy();angle_ref[~ready]=np.nan
    nominal[~ready]=np.nan
    destination=OUT/f'user{u}_eye{eye}.npz'
    tmp=destination.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**{k:v for k,v in m.items() if k!='reset_history'},**pi,
          quality_valid=valid,blink=q['blink'],unknown=q['unknown'],area_ratio=q['ratio'],
          source_readable=q['reason']!='source_image_unreadable',
          geometry_native=geometry,regressed_geometry_diagnostic=q['reg_geometry'],
          calibrated_pupil_reference_ray=angle_ref,settled_nominal_reference_ray=nominal,
          quality_label=np.where(q['valid'],0,np.where(q['blink'],1,2)).astype(np.int8))
    tmp.replace(destination)
    ranges=pi['packet_ranges']; roles=m['subject_role']
    counts={str(role):dict(frames=int((roles==role).sum()),valid=int(((roles==role)&valid).sum()),
       ready=int(((roles==role)&ready).sum()),nominal_scored=int(((roles==role)&np.isfinite(nominal).all(1)).sum())) for role in np.unique(roles)}
    report=dict(user=u,eye=eye,frames=len(valid),native_wh=[346,260],raw_events=len(ev),raw_n=16,
       complete_packets_in_valid_segments=int(ranges[:,4].sum()),discarded_segment_tail_events=int(ranges[:,5].sum()),
       rejected_or_unobserved_raw_events=int(len(ev)-(ranges[:,3]-ranges[:,2]).sum()),
       quality_counts={k:int(q[k].sum()) for k in ('valid','blink','unknown')},role_counts=counts,
       source_unreadable=int((q['reason']=='source_image_unreadable').sum()),
       prediction_ready=int(ready.sum()),ready_among_quality_valid=float(ready.sum()/max(valid.sum(),1)),
       calibration=cal_meta,index=str(destination),native_images=str(image_path),raw_event_file=str(event_path),
       source_manifest_sha256=manifest_digest(entry['index']),
       complete=True,reference='CAL-only polynomial pupil ray proxy + separate settled nominal screen target; not measured dynamic gaze',
       packet_range_columns=['first_frame','frame_stop','raw_start','raw_stop','complete_packets','pending_tail'],
       raw_event_format='9byte little-endian p:u1,y:u2,x:u2,t:u4; no spatial filtering before N count',
       quality_kind='frozen teacher pseudo-quality, unknown rejected separately from blink')
    save(destination.with_suffix('.json'),report)
    return report


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--once',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(EXP/'training_data.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    while True:
        stop();raw=read(SOURCE/'experiments/whole_dataset_inventory.json')
        if not raw['raw_complete']:
            status('waiting_for_complete_extraction',extracted_users=len(raw['users_completed']))
            if args.once:return
            time.sleep(30);continue
        report_path=EXP/'full_manifest_inventory.json'
        if not report_path.exists() or not read(report_path)['all27_available']:
            subprocess.run([sys.executable,'-B',str(R/'build_full_manifests.py')],check=True,cwd=R)
        manifest=read(report_path)
        if manifest['frames']!=378962 or manifest['streams']!=54:raise ValueError('Full archive/frame manifest mismatch')
        done=[];pending=[]
        for entry in manifest['entries']:
            stop();u,eye=entry['user'],entry['eye'];p=OUT/f'user{u}_eye{eye}.json'
            if p.exists():
                old=read(p)
                if old['source_manifest_sha256']!=manifest_digest(entry['index']):raise ValueError('Frozen manifest changed')
                if old['calibration']['status']!='fit':
                    old=prepare_stream(entry)
                done.append(old);continue
            quality=R/f'data/full_quality/user{u}_eye{eye}/summary.json'
            if not quality.exists():pending.append([u,eye]);continue
            status('joining_whole_stream',user=u,eye=eye,completed_streams=len(done))
            result=prepare_stream(entry);done.append(result)
            print(json.dumps({k:result[k] for k in ('user','eye','frames','complete_packets_in_valid_segments','prediction_ready')}) ,flush=True)
        cal_missing=[[x['user'],x['eye']] for x in done if x['calibration']['status']!='fit']
        report=dict(utc=datetime.now(timezone.utc).isoformat(),expected_users=27,expected_streams=54,
           completed_streams=len(done),frames=sum(x['frames'] for x in done),pending_streams=pending,
           all27_complete=len(done)==54,calibration_missing=cal_missing,training_ready=len(done)==54 and not cal_missing,
           full_training_started=False,entries=done,
           next='Train baseline A across every TRAIN frame, including rejected frames for quality only; evaluate VAL after CAL, keep TEST closed.')
        save(EXP/'full_training_inventory.json',report)
        status('complete' if report['training_ready'] else 'waiting_for_quality_or_calibration',
               completed_streams=len(done),pending_streams=len(pending),calibration_missing=cal_missing)
        if args.once or len(done)==54:return
        time.sleep(30)

if __name__=='__main__':
    try:main()
    except BaseException as ex:
        status('stopped' if isinstance(ex,KeyboardInterrupt) else 'failed',error=repr(ex));raise

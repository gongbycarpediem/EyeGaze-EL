"""Read-only ZIP audit for one archived dataset. Does not import bundled code.
Run with Python (NumPy, OpenCV), optionally passing the v3.3 zip and 2026-12-14 folder.
Only this script's directory receives outputs. Use python -I to isolate imports.
"""
from pathlib import Path
from collections import Counter, defaultdict
import csv, hashlib, io, json, sys, zipfile
import os
if os.name=='nt':
    os.environ['PATH']=str(Path(sys.prefix)/'Library'/'bin')+os.pathsep+os.environ.get('PATH','')
import numpy as np
try:
    import cv2
except ImportError:
    sys.path.append('F:/Programs/Eye_gaze/Eye_gaze_v0.9.12/deps')
    import cv2

OUT = Path(__file__).resolve().parent
archive = Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads'/'EyeExperiment_v3.3.zip'
prev = Path(sys.argv[2]) if len(sys.argv)>2 else OUT.parents[1]/'2026-12-14'
Z = zipfile.ZipFile(archive)
old = zipfile.ZipFile(prev/'archives/success.zip')
cache = np.load(prev/'filtered.npz', allow_pickle=False)
ids, times, raw_y = (cache[k] for k in ['I','T','Y'])
B = 'EyeExperiment_v3.3/dataset/subjects/'
S = B + 'subject_000001/'
sha = lambda b:hashlib.sha256(b).hexdigest()
read = lambda x:json.loads(Z.read(x))
csvrows = lambda x:list(csv.DictReader(io.StringIO(Z.read(x).decode('utf-8-sig'))))
def put(name, rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def stat(v):
    v=np.asarray(v)
    return {k:round(float(f),7) for k,f in zip('n min median mean p95 p99 max'.split(),
            [len(v),v.min(),np.median(v),v.mean(),np.percentile(v,95),np.percentile(v,99),v.max()])}
def vec(a,k,typ=float):
    return np.array([typ(x[k]) for x in a])
def deg(a,b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b),axis=-1), (a*b).sum(axis=-1)))
def eye(p,ipd):
    x,y,z,yaw,_,roll=p.T
    yaw,roll=np.radians([yaw,roll])
    return np.column_stack([x+ipd/2*np.cos(roll)*np.cos(yaw),
                         y+ipd/2*np.sin(roll)*np.cos(yaw),z-ipd/2*np.sin(yaw)])
def refit(a):
    # Reconstruct offsets and fit independently. Never use a smooth row as input.
    by={int(r[0]):r[4:6] for r in a}
    assert len(by)==len(a)
    for t in by:
        off=[0]
        for side in [-1,1]:
            last=0
            for d in range(1,25):
                if d-last>6: break
                if t+side*d in by:
                    last=d
                    off.append(side*d)
        ok=len(off)>=4 and min(off)<0<max(off)
        if ok:
            design=np.vander(np.array(off,float),3,increasing=True)
            p=np.linalg.lstsq(design,[by[t+j] for j in off],rcond=None)[0][0].clip(0,127)
        else: p=by[t]
        yield [*p,int(ok)]
def spikes(t,p):
    near = (np.diff(t)>0)&(np.diff(t)<=10000)
    jump = near & (np.linalg.norm(np.diff(p,axis=0),axis=1)>3.00001)
    middle = jump[:-1]&jump[1:]&(np.linalg.norm(p[2:]-p[:-2],axis=1)<=1.00001)
    return int(jump.sum()), np.where(middle)[0]+1
def check_video(stim):
    content=Z.read(stim+'stimulus.mp4')
    movie=OUT/'stimulus.mp4'
    movie.write_bytes(content)
    labels=csvrows(stim+'gaze_labels.csv')
    c=cv2.VideoCapture(str(movie))
    assert c.isOpened() and abs(c.get(cv2.CAP_PROP_FPS)-float(labels[0]['fps']))<.001
    out=[]
    for k,l in enumerate(labels):
        ok,im=c.read()
        assert ok and im.shape[:2]==(int(l['video_height_px']),int(l['video_width_px']))
        yy,xx=np.nonzero(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)>127)
        assert len(xx)>0
        x,y=float(l['x_px']),float(l['y_px'])
        out.append(dict(frame=k,label_x=x,label_y=y,centroid_x=xx.mean(),centroid_y=yy.mean(),
                        n_bright=len(xx),error_px=np.hypot(xx.mean()-x,yy.mean()-y)))
    assert not c.read()[0]
    c.release()
    put('stimulus_check.csv',out)
    return stat(vec(out,'error_px'))

assert Z.testzip() is None
files = [s for s in Z.namelist() if s.startswith(S+'success/') and not s.endswith('/')]
assert set(files)=={S+x for x in old.namelist() if not x.endswith('/')}
assert all(Z.read(x)==old.read(x[len(S):]) for x in files)
records = sorted(x[:-len('metadata.json')] for x in files if x.endswith('metadata.json'))
assert len(records)==40 and len({read(r+'metadata.json')['stimulus_key'] for r in records})==1
stim=B+'stimuli/'+read(records[0]+'metadata.json')['stimulus_key']+'/'
video_err=check_video(stim)
original=csvrows(stim+'gaze_labels.csv')
failures=Counter()
for x in Z.namelist():
    if x.startswith(S+'failed/') and x.endswith('metadata.json'):
        m=read(x)
        st=x[:-13]+'speck_timing.json'
        error=m.get('error') or m['status']
        if 'Speck worker stopped' in error and st in Z.namelist(): error=read(st).get('error') or error
        failures[error.strip().splitlines()[-1]]+=1
data=defaultdict(list)
def add(**kwargs):
    for name,x in kwargs.items(): data[name].extend(np.atleast_1d(x).tolist())
result=[]; suspects=[]; slow=[]; total=Counter(); hot=np.zeros(128*128,dtype=int)
axis=Counter()
for r in records:
    i=int(r.rstrip('/')[-3:])
    m,q,tm=[read(r+s+'.json') for s in ['metadata','quality_report','speck_timing']]
    assert m['session_kind']=='formal' and m['recorded_eye']=='left' and m['subject']==1
    assert m['status']=='recorded_unvalidated' and q['sync_status']=='NOT_VALIDATED' and not q['errors']
    assert sha(Z.read(r+'gaze_labels_left.csv'))==m['left_labels_sha256']
    assert sha(Z.read(stim+'stimulus.mp4'))==m['video_sha256']
    assert sha(Z.read(stim+'gaze_labels.csv'))==m['labels_sha256']
    pr,po,lab=[csvrows(r+s+'.csv') for s in ['presentation','position_check','gaze_labels_left']]
    def load(fn,cols=None,dtype=float):
        return np.loadtxt(Z.open(r+fn+'.csv'),delimiter=',',skiprows=1,usecols=cols,dtype=dtype,ndmin=2)
    b,t,x,y,f=load('events',[0,1,3,4,5],np.int64).T
    assert all(row[2]=='Spike' and row[6]=='13' and not row[7] for row in
               list(csv.reader(io.StringIO(Z.read(r+'events.csv').decode('utf-8-sig'))))[1:])
    bn,before,after,count=load('event_batches',dtype=np.int64).T
    assert np.all(np.diff(t)>=0) and min(x.min(),y.min())>=0 and max(x.max(),y.max())<128 and set(f)=={0,1}
    assert np.array_equal(b,np.repeat(bn,count)) and np.all(after>=before) and np.array_equal(bn,np.arange(len(bn)))
    end_idx=np.cumsum(count)[count>0]-1
    epoch=tm['stopwatch_start_host_estimate_ns']
    rxgap=(after[count>0]-epoch-1000*t[end_idx])/1e6
    hist=np.bincount(128*y+x,minlength=len(hot))
    hot+=hist
    hot2=hist[79*128+97]+hist[57*128+53]
    a=load('events_manual_pupil_sliding')
    s=load('events_manual_pupil_sliding_smooth_245ms')
    assert np.array_equal(s[:,:6],a) and np.all(s[:,9]==245)
    assert np.all(a[:,1]==t[0]+5000*a[:,0]) and np.all(a[:,2]+a[:,3]==2*a[:,1])
    calc=np.array(list(refit(a)))
    assert np.array_equal(calc[:,2],s[:,8])
    fitdiff=np.abs(calc[:,:2]-s[:,6:8]).max(axis=1)
    assert fitdiff.max()<=.0005001
    keep=(a[:,2]>=t[0])&(a[:,3]<=t[-1])&(a[:,1]>=t[0]+320000)&np.isfinite(a).all(1)&(a[:,4:]>=0).all(1)&(a[:,4:]<128).all(1)
    a,s=a[keep],s[keep]
    tick,p,sm=a[:,1].astype(np.int64),a[:,4:],s[:,6:8]
    assert np.array_equal(tick,times[ids==i]) and np.array_equal(p.astype('f'),raw_y[ids==i])
    jumps,sp=spikes(tick,p)
    js,ss=spikes(tick,sm)
    change=np.linalg.norm(sm-p,axis=1)
    same=(np.diff(p,axis=0)==0).all(axis=1)
    # A flag is a review candidate, never an automatic deletion.
    # Event overlap in time for the three windows. Same indices in the original event stream.
    start_idx=np.searchsorted(t,a[:,2])
    end_idx=np.searchsorted(t,a[:,3])
    joint=np.maximum(np.minimum.reduce([end_idx[sp+d] for d in (-1,0,1)])-
                     np.maximum.reduce([start_idx[sp+d] for d in (-1,0,1)]),0)
    assert np.all(joint<=end_idx[sp]-start_idx[sp])
    fraction=joint/np.maximum(1,end_idx[sp]-start_idx[sp])
    if len(sp):add(spike_common_fraction=fraction)
    bins=(t-t[0])//100000
    pixels=y*128+x
    active=np.bincount(np.unique(bins*16384+pixels)%16384,minlength=16384)
    masked=(active>=max(5,.8*(bins[-1]+1)))&(hist>max(20,np.percentile(hist,99)*3))
    cnt=np.r_[0,np.cumsum(~masked[pixels])]
    add(hot_candidates=masked.sum(),hot_masked_fraction=masked[pixels].mean(),
        raw_window_count=end_idx-start_idx,masked_window_count=cnt[end_idx]-cnt[start_idx],
        raw_unique_sites=[len(np.unique(pixels[l:h])) for l,h in zip(start_idx,end_idx)],
        masked_unique_sites=[len(np.unique(pixels[l:h][~masked[pixels[l:h]]])) for l,h in zip(start_idx,end_idx)])
    total.update(both_flagged=int(masked[79*128+97] and masked[57*128+53]),
                 all_masked_events=int(masked[pixels].sum()),negative_rx_records=int(rxgap.min()<0))
    sp_index=dict(zip(sp,range(len(sp))))
    gaps=np.diff(a[sp,0])
    for j in sp:
        suspects.append(dict(record=i,frame=int(a[j,0]),device_time_us=tick[j],
                         shared_events=int(joint[sp_index[j]]),center_events=int(end_idx[j]-start_idx[j]),prev_x=p[j-1,0],prev_y=p[j-1,1],x=p[j,0],y=p[j,1],
                         next_x=p[j+1,0],next_y=p[j+1,1],smooth_x=sm[j,0],smooth_y=sm[j,1],
                         dt_left_ms=(tick[j]-tick[j-1])/1e3,dt_right_ms=(tick[j+1]-tick[j])/1e3))
    add(fit_error_px=fitdiff,shift_px=change,spike_gap_grids=gaps,dt_ms=np.diff(tick)/1e3,
        rx_gap_ms=rxgap,hot2_fraction=hot2/len(t),width_ms=(a[:,3]-a[:,2])/1e3)
    total.update(events=len(t),hot2_events=int(hot2),raw=len(keep),kept=len(a),pairs=len(same),
        same=int(same.sum()),no_fit=int((s[:,8]==0).sum()),changed=int((change>1e-6).sum()),
        raw_jumps=jumps,spikes=len(sp),smooth_jumps=js,smooth_spikes=len(ss),negative_rx=int((rxgap<0).sum()))

    ix=vec(pr,'stimulus_frame',int)
    assert np.array_equal(ix,np.arange(len(pr))%len(lab)) and len(pr)==len(lab)*m['stimulus_cycles']
    for k in ('x_px','y_px','t_start_s','t_end_s'):
        assert np.allclose(vec(lab,k),vec(original,k),rtol=0,atol=1e-8)
    u,v=vec(lab,'x_mm'),vec(lab,'y_mm')
    geo=m['left_eye_label_geometry']
    center=eye(np.array([geo['filtered_midpoint_pose']]),geo['ipd_mm'])[0]
    assert np.allclose(center,geo['left_iris_center_mm_camera_axes'])
    screen=np.column_stack((u[ix],v[ix],np.zeros(len(pr))))
    rays=screen+center
    xx,yy,zz=rays.T
    angles=np.degrees(np.column_stack((np.arctan2(xx,zz),np.arctan2(yy,np.hypot(zz,xx)))))
    observed=np.column_stack((vec(pr,'yaw_deg'),vec(pr,'pitch_deg')))
    assert np.allclose(angles,observed,atol=5.1e-7,rtol=0)
    t0,t1,plan=[vec(pr,k,int) for k in ('submit_before_ns','submit_after_ns','planned_host_ns')]
    assert np.all(t1>=t0) and np.all(np.diff(t1)>0)
    period=1000/float(lab[0]['fps'])
    speed=deg(rays[1:],rays[:-1])*1000/period
    late=(t0-plan)/1e6
    dt=np.diff(t0)/1e6
    dt1=np.diff(t1)/1e6
    for k in np.where((dt>1.5*period)|(dt1>1.5*period))[0]+1:
        slow.append(dict(record=i,frame=int(k),cycle=pr[k]['cycle'],stimulus_frame=ix[k],
                         interval_before_ms=dt[k-1],interval_after_ms=dt1[k-1],late_before_ms=late[k],
                         imshow_and_wait_ms=(t1[k]-t0[k])/1e6))
    ref=epoch+tick*1000
    assert ref[0]>=t1[0] and ref[-1]<m['playback_end_host_ns']
    def at(grid,ts=ref): return np.searchsorted(grid,ts,side='right')-1
    jj=at(t1)
    sched_deg=deg(rays[jj],rays[at(plan)])
    bracket=deg(rays[jj],rays[at(t0)])
    tm100=at(t1,ref-100000000)
    ok=tm100>=0
    tm100_deg=deg(rays[jj[ok]],rays[tm100[ok]])
    lookup={int(p['host_analysis_ns']):p for p in po}
    keys='filtered_x_mm filtered_y_down_mm filtered_z_mm filtered_yaw_deg filtered_pitch_deg filtered_roll_deg'.split()
    states=Counter(l['position_status'] for l in pr)
    fn=[]; poses=[]; ages=[]; future=0
    limits=np.array([15,15,30,3,3,3])
    for k,pres in enumerate(pr):
        if not pres['position_analysis_ns']:continue
        stamp=int(pres['position_analysis_ns'])
        srow=lookup[stamp]
        if stamp>t1[k]:
            future+=1
            continue
        if t1[k]-stamp>=500_000_000 or not all(srow[a] for a in keys):continue
        poses.append([float(srow[a]) for a in keys])
        fn.append(k)
        ages.append((t1[k]-int(srow['host_capture_after_ns']))/1e6)
    fn=np.array(fn,dtype=int)
    if len(fn):
        poses=np.array(poses)
        dynamic=screen[fn]+eye(poses,geo['ipd_mm'])
        delta=deg(dynamic,rays[fn])
        for n,val in zip(keys,(np.abs(poses-np.array([0,-35,500,0,0,0]))>limits).sum(0)):
            axis[n]+=int(val)
        add(pose_shift_deg=delta,pose_age_ms=ages,pose_z_mm=poses[:,2])
    else: delta=np.array([])
    age=(t0[0]-geo['analysis_ns'])/1e6
    add(latch_age_ms=age,before_interval_ms=dt,after_interval_ms=dt1,late_ms=late,call_ms=(t1-t0)/1e6,
        at_marks_planned_vs_after_deg=sched_deg,at_marks_before_vs_after_deg=bracket,
        at_marks_minus100_vs_after_deg=tm100_deg,nominal_speed_dps=speed,
        start_z_mm=center[2],angle_check_deg=np.abs(angles-observed).max(axis=1))
    total.update(states)
    total.update(frames=len(pr),gate_ready=int(m['position_gate_ready']),
                 active_gate_ok=int(m['position_at_manual_start']=='IN_RANGE'),man_override=int(m['position_manual_override']),
                 calibrated=int(m['nose_at_manual_start']['calibrated']),pre_ok=int(m['position_after_preroll']['status']=='IN_RANGE'),
                 pre_ready=int(m['position_after_preroll']['ready']),future_pose=future,
                 no_in_range=int(not states['IN_RANGE']),at_least_80=int(states['IN_RANGE']>=len(pr)*.8),
                 long_before=int((dt>1.5*period).sum()),long_after=int((dt1>1.5*period).sum()),
                 late_over_frame=int((late>period).sum()),at_marks_plan_gt5=int((sched_deg>5).sum()))
    result.append(dict(record=i,cycles=m['stimulus_cycles'],events=len(t),hot2_pct=round(100*hot2/len(t),2),
                  rx_gap_min_ms=round(rxgap.min(),3),rx_gap_p50_ms=round(np.median(rxgap),3),
                  hot_candidates=int(masked.sum()),hot_pct=round(100*masked[pixels].mean(),2),raw=len(keep),kept=len(tick),same_pairs=int(same.sum()),raw_jumps=jumps,
                  spikes=len(sp),smooth_spikes=len(ss),smooth_unfit=int((s[:,8]==0).sum()),
                  raw_smooth_mean_px=round(change.mean(),4),at_start=m['position_at_manual_start'],
                  start_ready=int(m['position_gate_ready']),pre_status=m['position_after_preroll']['status'],
                  start_eye_z_mm=round(center[2],2),latch_age_ms=round(age,1),
                  frames=len(pr),pos_ok=states['IN_RANGE'],pos_out=states['OUT_OF_RANGE'],pos_unknown=states['UNKNOWN'],
                  pos_ok_pct=round(100*states['IN_RANGE']/len(pr),2),pose_compared=len(delta),
                  pose_shift_p50_deg=round(np.median(delta),3) if len(delta) else '',
                  pose_shift_p95_deg=round(np.percentile(delta,95),3) if len(delta) else '',
                  max_before_interval_ms=round(dt.max(),2),max_after_interval_ms=round(dt1.max(),2),
                  max_late_ms=round(late.max(),2),late_over_frame=int((late>period).sum()),
                  marks_plan_after_mean_deg=round(sched_deg.mean(),3),marks_plan_after_gt5=int((sched_deg>5).sum()),
                  marks_before_after_mean_deg=round(bracket.mean(),3)))
put('records.csv',result)
put('flagged_marks.csv',suspects)
if slow: put('slow_intervals.csv',slow)
summary=dict(archive_sha256=sha(archive.read_bytes()),old_matching_files=len(files),n_records=len(records),
             stimulus_id=m['stimulus_key'],video_error_px=video_err,archived_failures=failures,
             counts=total,filtered_out_by_axis=axis,top_pixels_xy_counts=[[int(j%128),int(j//128),int(hot[j])] for j in np.argsort(hot)[::-1][:6]],
             dt_ms=Counter(data['dt_ms']),width_ms=Counter(data['width_ms']),
             gaps_4_or_5=sum(x in (4,5) for x in data['spike_gap_grids']),
             stats={name:stat(values) for name,values in data.items()})
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(summary['counts'])

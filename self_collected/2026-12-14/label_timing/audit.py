"""Check training labels against the archived sliding export. Assess cycle repeatability."""
from pathlib import Path
import numpy as np, zipfile, json, csv
P=Path(__file__).resolve().parent
S=P.parent
a=np.load(S/'filtered.npz')
r,t,y=a['I'],a['T'],a['Y']
assert len(r)==43248
def write(name,rows):
    with (P/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def compare(x,y,delta):
    b=np.roll(y,-delta,axis=0)
    m=np.isfinite(x[:,0]+b[:,0])
    a=x[m]-x[m].mean(0);b=b[m]-b[m].mean(0)
    return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()),int(m.sum())
labels=[];rep=[];points=[];pairs=[]
with zipfile.ZipFile(S/'archives/success.zip') as z:
    for i in range(1,41):
        path=f'success/record_{i:03}/'
        def load(n):return np.loadtxt(z.open(path+n+'.csv'),delimiter=',',skiprows=1)
        def tab(n):return list(csv.DictReader(z.read(path+n+'.csv').decode('utf-8-sig').splitlines()))
        raw=load('events_manual_pupil_sliding')
        sm=load('events_manual_pupil_sliding_smooth_245ms')
        np.testing.assert_array_equal(raw,sm[:,:6])
        v=r==i;ts=t[v];xy=y[v]
        assert np.all(np.diff(raw[:,1])>0)
        k=np.searchsorted(raw[:,1],ts)
        np.testing.assert_array_equal(ts,raw[k,1])
        np.testing.assert_array_equal(xy,raw[k,4:6].astype(y.dtype))
        labels.append(dict(record=i,raw_rows=len(raw),kept=len(k),matched_raw=len(k),diff_from_smooth=int(np.any(raw[k,4:6]!=sm[k,6:8],axis=1).sum()),
                           adjacent_equal=int(np.all(xy[1:]==xy[:-1],axis=1).sum()),adjacent=len(k)-1))
        if i==16:
            for idx in k[np.isin(raw[k,0],[1040,1041,1042])]:
                pairs.append(dict(record=i,frame=int(raw[idx,0]),t_us=int(raw[idx,1]),used_x=raw[idx,4],used_y=raw[idx,5],smooth_x=sm[idx,6],smooth_y=sm[idx,7]))
        shots=tab('presentation');targets=tab('gaze_labels_left')
        assert len(targets)==68 and all(int(q['stimulus_frame'])==f%68 for f,q in enumerate(shots))
        h0=int(json.loads(z.read(path+'speck_timing.json'))['stopwatch_start_host_estimate_ns'])
        h=np.array([int(row['submit_after_ns'])-h0 for row in shots],dtype='int64')
        j=np.searchsorted(h,ts.astype('int64')*1000,side='right')-1
        assert np.all(j>=0) and np.all(np.diff(h)>0)
        # Frame medians are for this diagnostic only. No timestamps or pupil positions are imputed.
        traj=np.full((len(shots)//68,68,2),np.nan)
        for f in np.unique(j):
            cycle,frame=divmod(f,68);q=j==f
            cx,cy=traj[cycle,frame]=np.median(raw[k[q],4:6],axis=0)
            points.append(dict(record=i,cycle=cycle+1,stimulus_frame=frame,submitted_us=round(h[f]/1000,3),
                target_x_mm=targets[frame]['x_mm'],target_y_mm=targets[frame]['y_mm'],n=int(q.sum()),x=round(cx,3),y=round(cy,3)))
        for c in range(1,len(traj)-1):
            x,b=traj[c:c+2]
            if min(np.isfinite(x[:,0]).sum(),np.isfinite(b[:,0]).sum())<60: continue
            shifts=np.arange(-34,34)
            co,n=zip(*[compare(x,b,int(s)) for s in shifts])
            best=int(np.argmax(co))
            rep.append(dict(record=i,first_cycle=c+1,second_cycle=c+2,valid_common=n[34],corr_same_frame=co[34],
                            best_relative_shift_frames=shifts[best],corr_after_scan=co[best],valid_shifted=n[best],
                            max_submit_gap_ms=round(np.diff(h[68*c:68*(c+2)]).max()/1e6,2)))
write('label_source.csv',labels);write('example_016.csv',pairs);write('target_repeat.csv',rep);write('frame_centers.csv',points)
for key in list(labels[0])[1:]:print(key,sum(q[key] for q in labels))
for name,sub in [('all',rep),('late',[row for row in rep if row['record']>=32])]:
    print(name,len(sub),'median',np.median([row['corr_same_frame'] for row in sub]),'range',np.min([row['corr_same_frame'] for row in sub]),np.max([row['corr_same_frame'] for row in sub]))
print('36',[row for row in rep if row['record']==36])

"""Fixed-prediction sensitivity for the local latent_v1 project. No training, no re-calibration."""
from pathlib import Path
import sys,zipfile,csv,json,os
if os.name=='nt': os.environ['PATH']=str(Path(sys.prefix)/'Library'/'bin')+os.pathsep+os.environ.get('PATH','')
import numpy as np
out=Path(__file__).resolve().parent
base = Path(sys.argv[2]) if len(sys.argv)>2 else out.parents[1]/'2026-12-14'
project=base/'latent_v1'
sys.path.insert(0,str(project))
from common import cams, optical, error, savecsv, VAL, TEST, TRAIN
z=zipfile.ZipFile(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads'/'EyeExperiment_v3.3.zip')
npz=np.load(base/'filtered.npz',allow_pickle=False)
r,t,y=(npz[k] for k in ('I','T','Y'))
c=cams(r,y)
sm=np.zeros_like(y,dtype=float)
pos=np.full(len(r),'',dtype='<U16')
lag=np.zeros(len(r))
screen=np.zeros((len(r),2))
for i in np.unique(r):
    p=f'EyeExperiment_v3.3/dataset/subjects/subject_000001/success/record_{i:03d}/'
    m=r==i
    a=np.loadtxt(z.open(p+'events_manual_pupil_sliding_smooth_245ms.csv'),delimiter=',',skiprows=1)
    hit=a[np.searchsorted(a[:,1],t[m])]
    assert np.array_equal(hit[:,1],t[m]) and np.array_equal(hit[:,4:6].astype('f'),y[m])
    sm[m]=hit[:,6:8]
    tab=list(csv.DictReader(z.read(p+'presentation.csv').decode('utf-8-sig').splitlines()))
    ss=np.array([int(x['submit_after_ns']) for x in tab])
    start=json.loads(z.read(p+'speck_timing.json'))['stopwatch_start_host_estimate_ns']
    j=np.searchsorted(ss,start+t[m]*1000,side='right')-1
    assert np.all(j>=0)
    pos[m]=np.array([x['position_status'] for x in tab])[j]
    lag[m]=np.array([float(x['lateness_ms']) for x in tab])[j]
    screen[m]=np.array([[float(x['yaw_deg']),float(x['pitch_deg'])] for x in tab])[j]
with (out/'flagged_marks.csv').open(encoding='utf-8-sig') as f:
    fl={(int(x['record']),int(x['device_time_us'])) for x in csv.DictReader(f)}
flags=np.array([key in fl for key in zip(r,t)])
assert flags.sum()==len(fl)
eligible=np.isin(r,VAL+TEST)
ref,processed=(optical(pt[eligible].astype(float),c[eligible]) for pt in (y,sm))
raw=[]; filt=[]; target=[]
for seed in (42,43,44):
    q=np.loadtxt(project/f'run{seed}/predictions.csv',delimiter=',',skiprows=1)
    assert np.array_equal(q[:,:2],np.c_[r[eligible],t[eligible]])
    np.testing.assert_allclose(q[:,4:6],ref,atol=1e-6)
    pred=q[:,12:14]
    e=error(pred,ref)
    np.testing.assert_allclose(e,q[:,18],atol=1e-6)
    raw.append(e)
    filt.append(error(pred,processed))
    target.append(error(pred,screen[eligible]))
rows=[]
for split,ids in [('val',VAL),('test',TEST)]:
    for k,sub in {'all':True,'no_flag':~flags,'flag':flags,'in_range':pos=='IN_RANGE',
                  'out':pos=='OUT_OF_RANGE','unknown':pos=='UNKNOWN','records_without_flags':~np.isin(r,r[flags]),
                  'late_under_one_frame':lag<1000/30}.items():
        use=(np.isin(r,ids)&sub)[eligible]
        if use.sum()==0: continue
        mean=lambda a:np.mean(np.asarray(a)[:,use])
        rows.append(dict(split=split,group=k,n=int(use.sum()),raw_deg=mean(raw),smooth_deg=mean(filt),
                    delta_deg=mean(filt)-mean(raw),screen_zero_lag_deg=mean(target),
                    ref_difference_deg=error(ref[use],processed[use]).mean()))
savecsv(out/'fixed_predictions.csv',rows)
print('Flags by split',[(name,int(flags[np.isin(r,g)].sum())) for name,g in [('train',TRAIN),('val',VAL),('test',TEST)]])
for a in rows: print(*[round(v,4) if isinstance(v,float) else v for v in a.values()])

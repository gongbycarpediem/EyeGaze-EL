import numpy as np,json,csv,zipfile
from pathlib import Path
d=np.load('inputs.npz');r=list(csv.DictReader(open('records.csv')))
def a(k):return np.array([float(t[k]) for t in r])
print('total',[sum(a(k)) for k in ('events','seconds','labels','used','frames','pass_frames')],sum(a('pose')>=.8),set(t['sync'] for t in r))
print('max gap',max(a('maxgap_ms')),np.argmax(a('maxgap_ms'))+1,'steps',np.unique(a('step_us'),return_counts=True))
print('hot',np.percentile(a('top2'),[0,50,100]),np.median(d['X'][:,:2].sum((1,2,3))))
for j in d['hits'].sum(0).argsort()[-5:]:print(j%128,j//128,d['hits'][:,j].sum(),sum(d['hits'][:,j]>500))
for l,h in [(1,1),(2,7),(8,27),(28,40)]:print(l,h,a('y')[l-1:h].mean())
o=zipfile.ZipFile('archives/record_001.zip')
old=np.loadtxt(o.open('record_001/events_manual_pupil_50ms.csv'),delimiter=',',skiprows=1)
_,j,k=np.intersect1d(old[:,1],d['T'][d['I']==1],return_indices=True)
print('delta',np.median(d['Y'][k]-old[j,4:],axis=0))
from project_paths import RESEARCH as base
counts=[];n=0;duration=0;frames=0
for user in (1,*range(4,21)):
 for eye in (0,1):
  p=base/f'Eye_gaze_v0.9.499/data/full_training/user{user}_eye{eye}'
  meta=json.loads(p.with_suffix('.json').read_text());n+=meta['raw_events'];frames+=meta['frames']
  e=np.memmap(base/f'Eye_gaze_v0.9.498/data/raw/user{user}/{eye}/events.aerdat',mode='r',dtype='u1,<u2,<u2,<u4',shape=(meta['raw_events'],))
  t=e['f3'];duration+=(int(t[-1])-int(t[0]))/1e6
  u=np.load(p.with_suffix('.npz'))['timestamp_us'].astype('int64')
  counts.extend(np.searchsorted(t,u,'right')-np.searchsorted(t,u-80000,'right'))
print('ebv',n,duration,frames,np.percentile(counts,[10,50,90]))

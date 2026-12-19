import numpy as np,zipfile,json,csv,hashlib,os
from pathlib import Path
os.chdir(Path(__file__).parent)
z=zipfile.ZipFile('archives/success.zip')
o=zipfile.ZipFile('archives/record_001.zip')
assert z.read('success/record_001/events.csv')==o.read('record_001/events.csv')
X=[];Y=[];I=[];T=[];rows=[];hits=[];seen=set()
for i in range(1,41):
 p=f'success/record_{i:03}/'
 def read(name):return z.open(p+name)
 h=hashlib.sha256(read('events.csv').read()).hexdigest()
 assert h not in seen
 seen.add(h)
 t,x,y,f=np.loadtxt(read('events.csv'),delimiter=',',skiprows=1,usecols=(1,3,4,5),dtype=np.int64).T
 assert (np.diff(t)>=0).all() and min(x.min(),y.min())>=0 and max(x.max(),y.max())<128 and set(f)=={0,1}
 q=json.load(read('quality_report.json'))
 a=np.loadtxt(read('events_manual_pupil_sliding.csv'),delimiter=',',skiprows=1,ndmin=2)
 b=a[(a[:,2]>=t[0])&(a[:,3]<=t[-1])&(a[:,1]>=t[0]+320000)&np.isfinite(a).all(1)&(a[:,4:]>=0).all(1)&(a[:,4:]<128).all(1)]
 u,idx=np.unique(b[:,1].astype('int64'),return_index=True);v=b[idx,4:]
 if i==1:
  old=np.loadtxt(o.open('record_001/events_manual_pupil_50ms.csv'),delimiter=',',skiprows=1)
  _,j,k=np.intersect1d(old[:,1],u,return_indices=True)
  print('old vs new',len(j),np.percentile(np.linalg.norm(old[j,4:]-v[k],axis=1),[50,90,100]) if len(j) else '-')
 pix=y*128+x;hist=np.bincount(pix,minlength=16384);hits.append(hist)
 code=(f*1024+(y//4)*32+x//4)
 def window(ms):
  lo=np.searchsorted(t,u-ms*1000,'right');hi=np.searchsorted(t,u,'right')
  count=hi-lo;rr=np.repeat(np.arange(len(u)),count)
  ids=np.arange(len(rr))+np.repeat(lo-np.cumsum(count)+count,count)
  return np.bincount(rr*2048+code[ids],minlength=len(u)*2048).reshape(-1,2,32,32).clip(0,255).astype('uint8')
 short=window(80);X.append(np.concatenate([short,window(320)],1));Y.append(v);I.extend([i]*len(u));T.extend(u)
 rows.append(dict(record=i,events=len(t),seconds=(t[-1]-t[0])/1e6,labels=len(a),used=len(u),x=v[:,0].mean(),y=v[:,1].mean(),step_us=np.median(np.diff(u)),maxgap_ms=np.diff(u).max()/1000,pose=q['position']['pass_frame_fraction'],frames=q['timing']['presented_frames'],pass_frames=q['position']['frame_status'].get('IN_RANGE',0),sync=q['sync_status'],median80=np.median(short.sum((1,2,3))),top2=np.sort(hist)[-2:].sum()/len(t),hash=h))
with open('records.csv','w',newline='') as file:
 w=csv.DictWriter(file,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
np.savez('inputs.npz',X=np.concatenate(X),Y=np.concatenate(Y).astype('f'),I=I,T=T,hits=hits)
print('done',len(I))

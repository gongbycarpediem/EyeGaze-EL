"""Shared data boundaries and angle conventions. Positive yaw right, pitch up."""
from pathlib import Path
import sys,os,json,csv,zipfile,hashlib
import numpy as np
P=Path(__file__).resolve().parent
S=P.parent
_lab=Path('E:/work/Programming/Eyegaze_data_generator')
GEN=Path(os.environ.get('EYE_LAB', _lab if _lab.is_dir() else P.parents[2]/'Eyegaze_data_generator'))
DATA=P/'generated'
TRAIN=(*range(1,24),28,29,30,31)
VAL=(24,25,26,27)
TEST=tuple(range(32,41))
MOUNTS=[(1,),tuple(range(2,8)),tuple(range(8,28)),tuple(range(28,41))]
def savecsv(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dump(p,v):
    Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False,default=lambda a:a.tolist()),encoding='utf-8')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def camera(s):
    return np.r_[s['offset'],s['scale'],np.asarray(s['rotation']).ravel(),s['sign']]
def rays(angles):
    h,v=np.moveaxis(np.deg2rad(angles),-1,0)
    return np.stack([np.sin(h)*np.cos(v),-np.sin(v),np.cos(h)*np.cos(v)],axis=-1)
def angles(ray):
    return np.rad2deg(np.stack((np.arctan2(ray[...,0],ray[...,2]),-np.arcsin(np.clip(ray[...,1],-1,1))),axis=-1))
def project(g,c):
    m=np.asarray(c)[...,3:12].reshape((*np.shape(c)[:-1],3,3))
    return c[...,:2]+c[...,2:3]*(m@rays(g)[...,None])[...,:2,0]
def optical(y,c):
    q=(y-c[...,:2])/c[...,2:3]
    q=q/np.maximum(1,np.linalg.norm(q,axis=-1,keepdims=True))
    z=c[...,12:13]*np.sqrt(np.maximum(0,1-(q*q).sum(-1,keepdims=True))+1e-6)
    m=c[...,3:12].reshape((*np.shape(c)[:-1],3,3))
    a=(np.concatenate((q,z),axis=-1)[...,None,:]@m)[...,0,:]
    return angles(a/np.linalg.norm(a,axis=-1,keepdims=True))
def error(g,h):
    a,b=rays(g),rays(h)
    return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a,b),axis=-1),(a*b).sum(-1)))
def capture():
    with np.load(S/'filtered.npz') as a:
        x,r,t,y=(a[k] for k in ('X','I','T','Y'))
    assert x.shape==(43248,4,32,32) and set(np.unique(r))==set(TRAIN+VAL+TEST)
    return x,r,t,y
def cams(r,y):
    models=read(S/'angular/temporary_calibration.json')
    bases=[]
    for row in (models['val'],models['late']):
        assert set(range(row['fit_records'][0],row['fit_records'][1]+1))<=set(TRAIN)
        bases.append(camera(row['model']['sphere']))
    # The first two mounting groups have no sphere. Transfer scale/rotation only.
    cams=np.empty((len(r),13))
    for i,recs in enumerate(MOUNTS):
        c=bases[int(i==3)].copy()
        if i<2:
            assert set(recs)<=set(TRAIN)
            c[:2]+=np.median(y[np.isin(r,recs)],0)-np.median(y[np.isin(r,[20,21,22,23])],0)
        cams[np.isin(r,recs)]=c
    return cams
def tab(z,p):return list(csv.DictReader(z.read(p+'.csv').decode('utf-8-sig').splitlines()))
def metadata(z,i):
    return json.loads(z.read(f'success/record_{i:03}/metadata.json'))
def profile():
    DATA.mkdir(exist_ok=True)
    x,r,t,y=capture();c=cams(r,y);tr=np.isin(r,TRAIN)
    profiles=[]
    with zipfile.ZipFile(S/'archives/success.zip') as z:
        for i in TRAIN:
            a=metadata(z,i);m=r==i;cfg=a['geometry']
            assert a['recorded_eye']=='left' and a['subject']==1
            profiles.append(dict(record=i,subject=a['subject'],geometry=cfg,eye_mm=a['left_eye_label_geometry']['left_iris_center_mm_camera_axes'],
                screen_pixels=a['screen_pixels'],iris_mm=a['position_settings']['iris_mm'],ipd_mm=a['position_settings']['ipd_mm'],
                cam=c[m][0],center=np.median(y[m],0),freq80=int(np.median(x[m,:2].sum((1,2,3))))))
    # Estimate activity of fixed pixels after the existing hot pixel mask, train only.
    h=np.load(S/'filtered.npz')['hits'][np.array(TRAIN)-1].astype(float)
    h[:,[79*128+97,57*128+53]]=0
    b=np.median(h/np.maximum(h.sum(1,keepdims=True),1),axis=0)
    b=.96*b/b.sum()+.04/len(b);b[[79*128+97,57*128+53]]=0
    np.save(DATA/'background.npy',b/b.sum())
    dump(DATA/'capture_profile.json',dict(width=128,height=128,eye='left',feature_codes=[0,1],bin_us=5000,
        source_train_records=TRAIN,records=profiles,activity80_percentiles=np.percentile(x[tr,:2].sum((1,2,3)),[10,50,90]),
        assumptions=['feature polarity assignment randomized in simulation','proxy sphere, unmeasured intrinsics/extrinsics',
                     'simulate delay, contrast and dropout, no hardware synchronization ground truth']))
if __name__=='__main__':profile()

"""From raw EBV images. Never import a model, optical outputs or pupil labels."""
from pathlib import Path
import os,json,math,hashlib,sys
import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
OUT=HERE/'from_zero'
DATA=Path(os.environ.get('EBV_RAW','F:/Programs/Eye_gaze/Eye_gaze_v0.9.499/data'))
TRAIN=[1,*range(4,21)]
VAL=[2,21,22,23]
FIELDS=('index','timestamp_us','screen_col_row','subject_role','stimulus',
        'calibration_fit_window','stable_nominal_window','source_readable')


def check():
    for folder in (OUT,HERE,HERE.parent,DATA.parent.parent):
        if any((folder/name).exists() for name in ('STOP','STOP.txt','STOP_TRAINING','STOP_TRAINING.txt')):
            raise SystemExit(f'Paused at {folder}')


def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(path,data):
    tmp=path.with_suffix('.tmp')
    if path.suffix=='.json':
        tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    else:torch.save(data,tmp)
    tmp.replace(path)


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def screen(p):
    return unit(np.c_[(p-np.array([960.,540.]))*(1016./np.hypot(1920,1080)),np.full(len(p),400.)])


def angle(a,b):
    a=unit(np.asarray(a,dtype=np.float64));b=unit(np.asarray(b,dtype=np.float64))
    return np.degrees(2*np.arctan2(np.linalg.norm(a-b,axis=1),np.linalg.norm(a+b,axis=1)))


@torch.no_grad()
def locate(im):
    """Fixed dark-spot contrast search and weighted moments; current pixels only."""
    raw=im.float().unsqueeze(1)
    dev=raw.device
    # A local region must be dark both absolutely and compared to its surround.
    small=F.avg_pool2d(raw.clamp_max(45.),4)[:,0]
    dark=(1.-small/26.).clamp(0,1)
    def mean(x,k):
        x=x.unsqueeze(1)
        x=F.avg_pool2d(x,(1,k),1,(0,k//2),count_include_pad=False)
        return F.avg_pool2d(x,(k,1),1,(k//2,0),count_include_pad=False)[:,0]
    y,x=torch.meshgrid(torch.arange(65,device=dev)*4+1.5,torch.arange(86,device=dev)*4+1.5,indexing='ij')
    prior=.17*(((x-173.)/145.)**6+((y-130.)/119.)**6)
    heat=.55*mean(dark,5)+.45*mean(dark,9)-.60*mean(dark,21)-prior
    peak=heat.flatten(1).argmax(1)
    pos=torch.stack([x.flatten()[peak],y.flatten()[peak]],-1)
    score=heat.flatten(1).amax(-1)
    u=torch.arange(32,device=dev,dtype=torch.float32)-15.5
    v,h=torch.meshgrid(u,u,indexing='ij')
    vec=torch.stack([h,v],-1)*2.
    def crop(pos):
        grid=(pos[:,None,None,:]+vec+.5)*raw.new_tensor([2./346.,2./260.])-1.
        return F.grid_sample(raw,grid,align_corners=False,padding_mode='border')[:,0]
    for i in range(3):
        im32=crop(pos)
        low=im32[: ,11:21,11:21].flatten(1).median(-1).values.clamp(0,30)
        high=im32.flatten(1).median(-1).values
        th=low+((high-low)*.42).clamp(6.,19.)
        w=torch.sigmoid((th[:,None,None]-im32)/2.4)
        # Suppress unrelated lashes near the edge of the crop.
        w=w*torch.exp(-((vec.square().sum(-1)/(31.**2))**3))
        mass=w.sum((1,2)).clamp_min(.001)
        rel=w/mass[:,None,None]
        delta=rel.flatten(1)@vec.reshape(-1,2)
        pos=pos+delta
    moments=rel.flatten(1)@torch.stack((vec[...,0]**2,vec[...,1]**2,vec[...,0]*vec[...,1]),-1).flatten(0,1)
    sd=(moments[:,:2]-delta**2).clamp_min(.01).sqrt()
    corr=(moments[:,2]-delta.prod(-1))/sd.prod(-1)
    aux=torch.cat([pos,sd,corr[:,None],score[:,None],mass[:,None]/512.,(high-low)[:,None]/60.],-1)
    assert aux.isfinite().all()
    return aux,crop(pos).round().clamp(0,255).to(torch.uint8)


def extract():
    OUT.mkdir(exist_ok=True)
    check()
    if (OUT/'raw.json').exists():raise FileExistsError(OUT/'raw.json')
    torch.set_num_threads(2)
    log=[]
    chunks=[]
    images=[]
    for u in TRAIN+VAL:
        for eye in (0,1):
            check()
            key=f'user{u}_eye{eye}'
            with np.load(DATA/'full_training'/(key+'.npz')) as z:
                fields={k:z[k] for k in FIELDS if k in z}
            role=fields['subject_role']
            keep=fields.get('source_readable',True)&(np.isin(role,['train','validation'])|
                        ((role=='cal')&fields['calibration_fit_window']))
            idx=np.flatnonzero(keep)
            # Rebuild settled periods directly from original time and target coordinates.
            t,stim,xy=(fields[k] for k in ('timestamp_us','stimulus','screen_col_row'))
            boundary=np.r_[0,np.flatnonzero((stim[1:]!=stim[:-1])|np.any(xy[1:]!=xy[:-1],axis=1))+1,len(t)]
            stable=np.zeros(len(t),bool)
            dt=np.median(np.diff(t))
            for a,b in zip(boundary[:-1],boundary[1:]):
                if stim[a]=='s':
                    stable[a:b]=t[a:b]>=max(t[a]+1_000_000,t[b-1]+int(dt)-500_000)
            assert np.array_equal(stable,fields['stable_nominal_window'])
            role=role[idx]
            cal=fields['calibration_fit_window'][idx]
            assert ((~cal)|stable[idx]).all()
            if u in VAL:
                assert (role[cal]=='cal').all() and (role[~cal]=='validation').all()
                assert not set(map(tuple,xy[idx[cal]]))&set(map(tuple,xy[idx[~cal&stable[idx]]]))
            else:assert (role=='train').all()
            im=np.load(DATA/'full_images'/(key+'.npy'),mmap_mode='r')
            assert im.shape==(len(t),260,346) and im.dtype==np.uint8
            batches=[]
            pix=hashlib.sha256()
            for start in range(0,len(idx),256):
                array=np.ascontiguousarray(im[idx[start:start+256]])
                pix.update(array)
                aux,patch=locate(torch.as_tensor(array,device='cuda'))
                batches.append(aux.cpu().numpy());images.append(patch.cpu().numpy())
            rows=dict(user=np.full(len(idx),u),eye=np.full(len(idx),eye),
                split=np.where(role=='train',0,np.where(role=='validation',1,2)),
                cal=cal,stable=stable[idx],xy=xy[idx],ts=t[idx],pursuit=stim[idx]=='p',
                index=fields['index'][idx],aux=np.concatenate(batches))
            chunks.append(rows)
            log.append(dict(user=u,eye=eye,n=int((role!='cal').sum()),cal=int(cal.sum()),
                            target=int((stable[idx]&(role!='cal')).sum()),pixels=pix.hexdigest()))
            print(key,log[-1]['target'],flush=True)
    data={k:np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
    assert [(data['split']==k).sum() for k in [0,1]]==[261663,41969]
    np.save(OUT/'patch.npy',np.concatenate(images))
    np.savez(OUT/'raw.npz',**data)
    save(OUT/'raw.json',dict(train=TRAIN,val=VAL,read_fields=FIELDS,streams=log,test_opened=False,
        code=digest(__file__),patch=digest(OUT/'patch.npy'),data=digest(OUT/'raw.npz')))


if __name__=='__main__':extract()

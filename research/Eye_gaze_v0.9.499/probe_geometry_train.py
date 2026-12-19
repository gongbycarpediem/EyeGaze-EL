"""TRAIN-only geometry diagnosis: fixed nine-point map vs denser original-style mapping.
No TEST/VAL files or learned checkpoints are read. No neural accuracy claim.
"""
from pathlib import Path
import os,sys,json,time
from datetime import datetime,timezone
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'Eye_gaze_v0.9.12/deps'))
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from angular_metrics import unit,error_deg,design,calibrate
from prepare_full_training import read,save,stop
OUT=R/'experiments/geometry_train_only'

def quad(c,g):
    mean=c.mean(0);scale=np.maximum(c.std(0),1e-3)
    w=np.zeros((6,2));x=design(c,mean,scale)
    if len(c)<6:x=x[:,3:];w[3:]=np.linalg.lstsq(x,g[:,:2]/g[:,2:],rcond=None)[0]
    else:w=np.linalg.lstsq(x,g[:,:2]/g[:,2:],rcond=None)[0]
    return dict(mean=mean,scale=scale,weight=w)

def sphere(c,g):
    # Orthographic projection of a unit gaze sphere, not identified anatomy.
    a=np.linalg.lstsq(np.c_[g,np.ones(len(g))],c,rcond=None)[0]
    u,s,vh=np.linalg.svd(a[:3].T,full_matrices=True)
    two=u@np.eye(2,3)@vh
    rot=np.vstack([two,np.cross(two[0],two[1])])
    scale=max(float(s.mean()),1.)
    p=np.r_[a[3],np.log(scale),Rotation.from_matrix(rot).as_rotvec()]
    def residual(p):
        rr=Rotation.from_rotvec(p[3:]).as_matrix()
        return ((g@rr[:2].T)*np.exp(p[2])+p[:2]-c).ravel()
    fit=least_squares(residual,p,max_nfev=300,loss='soft_l1',f_scale=2.,bounds=([-1000,-1000,np.log(1.),-20,-20,-20],[1500,1500,np.log(1000.),20,20,20]))
    rr=Rotation.from_rotvec(fit.x[3:]).as_matrix()
    sg=1 if np.median(g@rr[2])>=0 else -1
    return dict(offset=fit.x[:2],scale=np.exp(fit.x[2]),rotation=rr,sign=sg,fit_residual=float(np.mean(np.linalg.norm(residual(fit.x).reshape(-1,2),axis=1))))

def sphere_predict(c,m):
    q=(c-m['offset'])/m['scale'];rr=np.sum(q*q,1)
    out=rr>1
    q=q/np.maximum(1,np.sqrt(rr))[:,None]
    z=m['sign']*np.sqrt(np.maximum(0,1-np.sum(q*q,1)))
    return unit(np.c_[q,z]@m['rotation']),float(out.mean())

def median_targets(d,mask):
    ids=[];c=[];g=[]
    for xy in np.unique(d['screen_col_row'][mask],axis=0):
        ii=np.flatnonzero(mask&(d['screen_col_row']==xy).all(1))
        ids.extend(ii.tolist());c.append(np.median(d['geometry_native'][ii,:2],0));g.append(d['nominal_screen_ray'][ii[0]])
    return np.asarray(c,float),np.asarray(g,float),ids

def metric(pred,d,ids):
    e=error_deg(pred,d['nominal_screen_ray'][ids]);target=d['screen_col_row'][ids]
    mm=(target-np.array([960,540]))*(1016/np.linalg.norm([1920,1080]))
    small=(np.abs(np.degrees(np.arctan(mm[:,0]/400)))<=20)&(np.abs(np.degrees(np.arctan(mm[:,1]/400)))<=10)
    result={}
    for name,mask in [('full_field',np.ones(len(ids),bool)),('central40x20',small)]:
        x=e[mask];blocks=d['block_id'][ids][mask]
        bm=[float(x[blocks==b].mean()) for b in np.unique(blocks)]
        result[name]=dict(frames=len(x),blocks=len(bm),frame_mean_deg=float(x.mean()) if len(x) else None,block_macro_deg=float(np.mean(bm)) if bm else None,p90_deg=float(np.percentile(x,90)) if len(x) else None)
    return result

def main():
    started=time.perf_counter();rows=[]
    save(OUT/'protocol.json',dict(utc=datetime.now(timezone.utc).isoformat(),scope='36 TRAIN eyes only; all stable fixation frames in assigned full recordings; teacher geometry calibration diagnostic, not neural accuracy',train_users=[1,*range(4,21)],models=['existing9_quad','same9_sphere','halfgrid_quad','halfgrid_sphere'],split='sorted spatial checkerboard odd targets fit, even targets evaluate, always exclude original calibration blocks from evaluation; all comparisons share same held frames',sphere='our six-parameter weak-perspective unit-sphere projection; no claimed original 3D algorithm or measured eye anatomy',paper='https://arxiv.org/html/2004.03577v3',test_or_validation_access=False))
    for u in [1,*range(4,21)]:
      for eye in (0,1):
        stop();p=R/f'data/full_training/user{u}_eye{eye}.npz'
        with np.load(p) as z:d={k:z[k] for k in z.files}
        assert np.all(d['subject_role']=='train')
        good=d['quality_valid']&d.get('source_readable',np.ones(len(d['index']),bool))&np.isfinite(d['geometry_native']).all(1)&d['stable_nominal_window']
        xy=d['screen_col_row'];cols=np.unique(xy[good,0]);ys=np.unique(xy[good,1])
        # Spatial assignment uses targets, never teacher quality/errors.
        alls=d['stimulus']=='s';cols=np.unique(xy[alls,0]);ys=np.unique(xy[alls,1])
        parity=(np.searchsorted(cols,xy[:,0])+np.searchsorted(ys,xy[:,1]))%2
        nine=good&d['calibration_fit_window'];half=good&(parity==1)
        ev=np.flatnonzero(good&(parity==0)&~d['calibration_block'])
        c9,g9,id9=median_targets(d,nine);ch,gh,idh=median_targets(d,half)
        assert not np.intersect1d(ev,np.r_[id9,idh]).size
        meta=read(p.with_suffix('.json'));base=meta['calibration']
        row=dict(user=u,eye=eye,nine_targets=len(c9),half_targets=len(ch),held_frames=len(ev),results={})
        cp=d['geometry_native'][ev,:2]
        models={'existing9_quad':base,'same9_sphere':sphere(c9,g9),'halfgrid_quad':quad(ch,gh),'halfgrid_sphere':sphere(ch,gh)}
        for name,m in models.items():
            if 'sphere' in name:pr,out=sphere_predict(cp,m)
            else:pr=calibrate(cp,m);out=0.
            row['results'][name]=dict(metrics=metric(pr,d,ev),outside_projected_sphere=out)
        rows.append(row);save(OUT/'progress.json',dict(utc=datetime.now(timezone.utc).isoformat(),completed=len(rows),total=36,last=row))
        print(json.dumps(dict(user=u,eye=eye,targets=[len(c9),len(ch)],held=len(ev),means={k:v['metrics']['full_field']['frame_mean_deg'] for k,v in row['results'].items()})),flush=True)
    aggregate={}
    for method in rows[0]['results']:
        aggregate[method]={}
        for field in ('full_field','central40x20'):
            vals=[r['results'][method]['metrics'][field]['frame_mean_deg'] for r in rows]
            vals=[v for v in vals if v is not None]
            aggregate[method][field]=dict(eyes=len(vals),macro_eye_deg=float(np.mean(vals)),median_eye_deg=float(np.median(vals)))
    result=dict(utc=datetime.now(timezone.utc).isoformat(),complete=True,seconds=time.perf_counter()-started,rows=rows,aggregate=aggregate,test_or_validation_access=False)
    save(OUT/'complete.json',result);print(json.dumps(aggregate),flush=True)
if __name__=='__main__':main()

"""Fit per-eye geometry anew from RAW CAL images and their screen positions."""
from zero_data import OUT,DATA,TRAIN,VAL,screen,angle,check,save,digest,unit
import json,sys
import numpy as np
try:import scipy
except ImportError:sys.path.append(str(DATA.parents[1]/'Eye_gaze_v0.9.12/deps'))
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def poly(c):
    x,y=c.T
    return np.stack([x*x,x*y,y*y,x,y,np.ones_like(x)],-1)


def calibrate(aux,xy):
    """The caller slices designated calibration frames before invoking this."""
    coord=np.unique(xy,axis=0)
    pairs=[]
    for target in coord:
        a=aux[(xy==target).all(-1)]
        # Use the highest-contrast half of the CAL burst to reduce blink influence.
        c=a[a[:,5]>=np.median(a[:,5]),:2]
        pairs.append(np.median(c,axis=0))
    c=np.array(pairs,dtype=np.float64)
    rays=screen(coord)
    A=np.linalg.lstsq(np.c_[rays,np.ones(len(rays))],c,rcond=None)[0]
    u,s,v=np.linalg.svd(A[:3].T)
    mat=u@np.eye(2,3)@v
    rot=np.vstack([mat,np.cross(mat[0],mat[1])])
    init=np.r_[A[3].clip(-399,599),np.clip(s.mean(),41,169),Rotation.from_matrix(rot).as_rotvec()]
    def residual(q):
        mat=Rotation.from_rotvec(q[3:]).as_matrix()
        return (rays@mat[:2].T*q[2]+q[:2]-c).ravel()
    q=least_squares(residual,init,loss='soft_l1',f_scale=2.5,
          bounds=([-400.,-400.,40.,-20.,-20.,-20.],[600.,600.,170.,20.,20.,20.])).x
    rot=Rotation.from_rotvec(q[3:]).as_matrix()
    sign=1 if np.median(rays@rot[2])>0 else -1
    errs=np.linalg.norm(residual(q).reshape(-1,2),axis=-1)
    w=1./(1+(errs/12.)**2)
    cm=c.mean(0)
    V=poly((c-cm)/50.)
    reg=np.diag([.01,.01,.01,.002,.002,.0001])
    coef=np.linalg.solve(V.T@(V*w[:,None])+reg,V.T@(rays[:,:2]/rays[:,2:]*w[:,None]))
    return dict(points=coord.tolist(),spot=c.tolist(),offset=q[:2].tolist(),scale=float(q[2]),
                rot=rot.tolist(),sign=sign,cm=cm.tolist(),poly=coef.tolist(),residual_px=errs.tolist())


def describe(aux,model):
    """Prediction-time function. Takes image measurements and fixed CAL params."""
    c=aux[:,:2]
    q=(c-np.array(model['offset']))/model['scale']
    slack=1-np.square(q).sum(-1)
    depth=model['sign']*np.sqrt(np.maximum(slack,1.e-6))
    r=unit(np.c_[q,depth]@np.array(model['rot']))
    g=unit(np.c_[poly((c-np.array(model['cm']))/50.)@np.array(model['poly']),np.ones(len(c))])
    normal=model['sign']*np.array(model['rot'])[2]
    return np.c_[r,np.arcsinh((g-r)*4),np.broadcast_to(normal,r.shape),
                 slack.clip(-1,1),(aux[:,2]-aux[:,3])/(aux[:,2]+aux[:,3]+.001),
                 aux[:,4:8],aux[:,2:4]/12.].astype(np.float32)


def build(a):
    feats=np.zeros((len(a['aux']),17),np.float32)
    models={}
    for u in TRAIN+VAL:
        for side in (0,1):
            rows=(a['user']==u)&(a['eye']==side)
            cal=rows&a['cal']
            assert cal.sum()>0 and (a['split'][cal]==(0 if u in TRAIN else 2)).all()
            model=calibrate(a['aux'][cal],a['xy'][cal])
            model['cal_indices']=a['index'][cal].tolist()
            assert len(model['points']) in (8,9)
            models[f'{u}_{side}']=model
            feats[rows]=describe(a['aux'][rows],model)
    assert np.isfinite(feats).all()
    return feats,models


def main():
    check()
    a=dict(np.load(OUT/'raw.npz'))
    meta=json.loads((OUT/'raw.json').read_text())
    assert digest(OUT/'raw.npz')==meta['data']
    feats,models=build(a)
    np.save(OUT/'features.npy',feats)
    save(OUT/'calibration.json',dict(models=models,code=digest(__file__),raw=meta['data'],
                 features=digest(OUT/'features.npy'),test_opened=False))
    err=angle(feats[:,:3],screen(a['xy']))
    for u in TRAIN+VAL:
        m=(a['user']==u)&a['stable']&(a['split']!=2)
        print(u,m.sum(),round(err[m].mean(),3),round(np.median(err[m]),3),
              round(float((err[m]>20.).mean()),3))


if __name__=='__main__':main()

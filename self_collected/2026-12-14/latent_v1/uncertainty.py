"""Validation-only calibration of a reported pupil ellipse, never used to tune test predictions."""
from common import *
import torch
def norm(a):
    return np.linalg.norm((a[:,2:4]-a[:,6:8])/a[:,14:16],axis=1)
def main():
    dest=P/'report'
    rows=[]
    for seed in (42,43,44):
        path=P/f'run{seed}'
        data=np.loadtxt(path/'predictions.csv',delimiter=',',skiprows=1)
        val=data[np.isin(data[:,0],VAL)]
        assert len(val)==4977
        # Empirical quantile. Overlapping windows are not exchangeable, no coverage guarantee.
        scale=float(np.quantile(norm(val),.95,method='higher'))
        model=torch.load(path/'best.pt',map_location='cpu',weights_only=True)
        model['val_q95']=scale
        model['interval_records']=VAL
        torch.save(model,path/'online.pt')
        for split,groups in [('val',VAL),('late',TEST)]:
            a=data[np.isin(data[:,0],groups)]
            z=norm(a);axes=a[:,14:16]*scale
            rows.append(dict(seed=seed,split=split,n=len(a),val_q95=scale,
                      nominal_hit=(z<=np.sqrt(5.991465)).mean(),calibrated_hit=(z<=scale).mean(),
                      median_rx=np.median(axes[:,0]),median_ry=np.median(axes[:,1])))
    savecsv(dest/'ellipse.csv',rows)
    m=read(dest/'selected_by_validation.json')
    online=P/f"run{m['seed']}"/'online.pt'
    m.update(online_path=online.relative_to(P).as_posix(),online_sha=sha(online))
    dump(dest/'selected_by_validation.json',m)
if __name__=='__main__':main()

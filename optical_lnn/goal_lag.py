"""Train-only group step-response fit and an offline label-shift check."""
from zero_cal import least_squares,OUT,VAL,DATA,unit,save
import numpy as np
import json

G=OUT.parent/'one_degree'


def main():
    h=json.loads((G/'delay.json').read_text())
    t=np.asarray(h['time_ms'])
    prog=np.asarray(h['med_progress'])
    def f(q):
        start,decay=q
        return 1.-np.exp(-np.maximum(t-start,0.)/decay)
    z=least_squares(lambda q:f(q)-prog,[267,50],bounds=([0.,1.],[500.,500.])).x
    delays=[280,320,400,600,800]
    diff=np.zeros(len(delays),int)
    total=0
    a=dict(np.load(OUT/'raw.npz'))
    features=np.load(OUT/'features.npy',mmap_mode='r')
    trace=[]
    for u in VAL:
        for side in (0,1):
            with np.load(DATA/'full_training'/f'user{u}_eye{side}.npz') as x:
                s=(x['subject_role']=='validation')&x['stable_nominal_window']&x.get('source_readable',True)
                now=np.flatnonzero(s)
                ts=x['timestamp_us'];xy=x['screen_col_row']
                prev=np.searchsorted(ts,ts[now,None]-np.array(delays)[None]*1000,side='right')-1
                assert (prev>=0).all()
                diff+=np.any(xy[now,None,:]!=xy[prev],axis=-1).sum(0)
                total+=len(now)
            # Independent shape check. Exclude CAL, jumps in the recording and
            # small/disrupted transitions from this diagnostic only.
            ix=np.where((a['user']==u)&(a['eye']==side)&(a['split']==1))[0]
            bounds=(np.diff(a['xy'][ix],axis=0)!=0).any(1)|(np.diff(a['index'][ix])!=1)
            groups=np.split(ix,np.where(bounds)[0]+1)
            for l,r in zip(groups[:-1],groups[1:]):
                left=l[a['stable'][l]]
                right=r[a['stable'][r]]
                if min(len(left),len(right))<8 or a['index'][r[0]]-a['index'][l[-1]]!=1:continue
                x1=unit(np.median(features[left,:3],axis=0).astype(float))
                d=unit(np.median(features[right,:3],axis=0).astype(float))-x1
                if np.linalg.norm(d)<.17:continue
                yy=(features[r,:3]-x1)@d/(d@d)
                trace.append(np.interp(t*1000,a['ts'][r]-a['ts'][r[0]],yy))
    assert total==8011 and not diff.any()
    med=np.median(trace,axis=0)
    rep=dict(step_model='1-exp(-max(t-start,0)/decay)',time_ms=t.tolist(),fit=f(z).tolist(),
             start_ms=float(z[0]),decay_ms=float(z[1]),train_events=h['n_events'],
             diagnostic_events=len(trace),val_progress=med.tolist(),
             val_median_curve_rmse=float(np.sqrt(np.mean((f(z)-med)**2))),
             label_lags_ms=delays,changed_labels=diff.tolist(),n=total)
    save(G/'lag_fit.json',rep)
    for k in ('start_ms','decay_ms','diagnostic_events','val_median_curve_rmse','changed_labels'):print(k,rep[k])


if __name__=='__main__':main()

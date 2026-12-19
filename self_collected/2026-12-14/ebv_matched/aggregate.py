"""Unweighted mean of three matched runs, not an ensemble. Recheck all exported metrics."""
from pathlib import Path
import numpy as np,csv,json
D=Path(__file__).resolve().parent
R=D/'results'
def read(n):
    with (R/(n+'.csv')).open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def save(n,rows):
    with (R/(n+'.csv')).open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
groups={t:[t+'_'+str(seed) for seed in [42,43,44]] for t in ['post_matched','post_fullrate','scratch']}
groups.update({k:[k] for k in ['matched','fullrate','prior_cnn','prior_f500','constant']})
def field(table,split,m,k='mean_deg',rec=None):
    values=[r for r in table if r['split']==split and r['method']==m and (rec is None or int(r['record'])==rec)]
    assert len(values)==1
    return float(values[0][k])
def main():
    q=read('summary');rec=read('by_record')
    allpoints=np.genfromtxt(R/'predictions.csv',delimiter=',',names=True)
    d=np.load(D.parent/'filtered.npz')
    pick=((d['I']>=24)&(d['I']<=27))|(d['I']>=32)
    assert len(allpoints)==12326
    np.testing.assert_array_equal(allpoints['record'],d['I'][pick])
    np.testing.assert_array_equal(allpoints['t_us'],d['T'][pick])
    def ray(k):
        a,b=np.radians(allpoints[k+'_yaw']),np.radians(allpoints[k+'_pitch'])
        return np.c_[np.cos(b)*np.sin(a),-np.sin(b),np.cos(a)*np.cos(b)]
    def diff(a,b):
        return np.rad2deg(2*np.arcsin(np.clip(np.linalg.norm(a-b,axis=1)/2,0,1)))
    for group in groups.values():
        for arm in group:
            for key,other in [('pupil','manual'),('screen','screen')]:
                v=diff(ray(arm),ray(other))
                np.testing.assert_allclose(v,allpoints[arm+'_'+key+'_deg'],atol=4e-7,rtol=0)
                for split,keep in [('val',allpoints['record']<28),('late',allpoints['record']>=32)]:
                    assert abs(field(q,split,arm,'mean_deg' if key=='pupil' else 'screen_deg')-v[keep].mean())<1e-6
    result=[];segments=[];pairs=[];robust=[]
    for split,subset in [('val',range(24,28)),('late',range(32,41))]:
        for label,names in groups.items():
            v=[field(q,split,m) for m in names]
            row=dict(split=split,group=label,n_runs=len(names),mean_deg=np.mean(v),sample_sd_deg=np.std(v,ddof=1) if len(v)>1 else '',
                min_deg=min(v),max_deg=max(v))
            for k in ['px','screen_deg','median_deg','p95_deg','le5_deg','dx','dy']:
                row[k]=np.mean([field(q,split,m,k) for m in names])
            result.append(row)
        for j in subset:
            seg=dict(split=split,record=j,n=int(field(rec,split,'matched','n',j)))
            seg.update({g:np.mean([field(rec,split,k,'mean_deg',j) for k in names]) for g,names in groups.items()})
            segments.append(seg)
        for label,base in [('post_matched','matched'),('post_matched','scratch'),('post_matched','post_fullrate'),('post_matched','prior_f500'),('post_matched','prior_cnn'),('post_matched','constant'),('post_fullrate','fullrate'),('post_fullrate','scratch'),('post_fullrate','prior_cnn'),('post_fullrate','constant'),('scratch','prior_cnn')]:
            a=np.array([field(q,split,m) for m in groups[label]])
            b=np.array([field(q,split,m) for m in groups[base]])
            per=[s[base]-s[label] for s in segments if s['split']==split]
            pairs.append(dict(split=split,method=label,comparator=base,mean_gain_deg=np.mean(b-a),
                relative_pct=100*(b.mean()-a.mean())/b.mean(),wins_runs=int(np.sum(a<b)),
                wins_records=int(np.sum(np.array(per)>0)),records=len(per)))
    for row in read('sensitivity'):
        r={k:row[k] for k in ('split','cal','assumed_ms')}
        for g,names in groups.items():r[g]=np.mean([float(row[k]) for k in names])
        robust.append(r)
    save('group_scores',result);save('group_by_record',segments);save('differences',pairs);save('group_sensitivity',robust)
    for row in result: print(row['split'],row['group'],*[round(float(row[k]),3) for k in ['mean_deg','min_deg','max_deg','px','screen_deg']])
    print('Checks passed for every exported angle and timestamp.')
if __name__=='__main__':main()

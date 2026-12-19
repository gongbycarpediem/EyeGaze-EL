"""Reconcile per-point export with the checkpoint tables and run descriptive checks."""
from evaluate_pairs import OUT,SEEDS,SIZES,np,ae,save,degrees,S,csv,json

def read(f):
    with f.open(encoding='utf-8-sig') as src:return list(csv.DictReader(src))
def rays(yaw,pitch):
    x,p=np.deg2rad(yaw),np.deg2rad(pitch)
    return np.c_[np.sin(x)*np.cos(p),-np.sin(p),np.cos(x)*np.cos(p)]

def main():
    rows=read(OUT/'runs.csv')
    with (OUT/'predictions.csv').open() as f:
        h=f.readline().strip().split(',')
        arr=np.loadtxt(f,delimiter=',')
    assert arr.shape==(9897,135) and len(set(h))==135
    z={col:v for col,v in zip(h,arr.T)}
    a=np.load(S/'filtered.npz');r=a['I'];u=a['T'];y=a['Y'].astype(float)
    te=np.flatnonzero(r>=32);va=np.flatnonzero(np.isin(r,[24,25]))
    group=np.r_[va,te]
    np.testing.assert_array_equal(z['record'],r[group]);np.testing.assert_array_equal(z['t_us'],u[group])
    np.testing.assert_allclose(arr[:,3:5],y[group],atol=1e-6)
    man=rays(z['manual_yaw'],z['manual_pitch'])
    target=rays(z['screen_yaw'],z['screen_pitch'])
    cal=json.loads((S/'angular/temporary_calibration.json').read_text())['late']['model']
    ref=ae.rays_for(y[te],cal)
    fixed=y[(r>=28)&(r<=31)].mean(0)
    pr=ae.rays_for(np.tile(fixed,(len(te),1)),cal)
    baseline=degrees(pr,ref)
    screen=degrees(pr,target[len(va):])
    b=next(row for row in read(S/'angular/summary.csv') if row['split']=='late' and row['mode']=='cal_mean')
    np.testing.assert_allclose([baseline.mean(),screen.mean()],[float(b['mean_deg']),float(b['screen_mean_deg'])],atol=1e-5)
    flags=np.load(OUT/'audit/flags.npz')
    bad=flags['touch'][te];back=flags['back'][te]
    byrec=[];rec=r[te]
    counts=a['X'][te,:2].astype('i4').sum((1,2,3))
    for i in range(32,41):
        m=rec==i
        row=dict(record=i,n=int(m.sum()),constant_deg=baseline[m].mean(),median_80ms_events=np.median(counts[m]),x=y[te[m],0].mean(),y=y[te[m],1].mean(),
                 manual_screen_deg=degrees(ref[m],target[len(va):][m]).mean(),flagged=int(bad[m].sum()),returns=int(back[m].sum()))
        byrec.append(row)
    out=[]
    for size,n in SIZES:
        for arm in ('scratch','post'):
            scores=[];stats=[]
            for seed in SEEDS:
                run=next(rr for rr in rows if (rr['size'],rr['arm'],int(rr['seed']))==(size,arm,seed))
                key=f'{size}_{arm}_{seed}_'
                pred=rays(z[key+'yaw'],z[key+'pitch'])
                xy=np.c_[z[key+'x'],z[key+'y']]
                for k,e in [('deg',degrees(pred,man)),('screen_deg',degrees(pred,target)),('px',np.linalg.norm(xy-y[group],axis=1))]:
                    np.testing.assert_allclose(e,z[key+k],atol=3e-5,rtol=2e-6)
                    for t,es in [('val',e[:len(va)]),('late',e[len(va):])]:
                        assert abs(es.mean()-float(run[t+'_'+k]))<1e-5
                q=xy[len(va):]
                e=z[key+'deg'][len(va):];scores.append(e)
                means=np.empty_like(q);truth_mean=np.empty_like(q)
                for i in np.unique(rec):
                    m=rec==i
                    means[m]=q[m].mean(0);truth_mean[m]=y[te[m]].mean(0)
                frozen=degrees(ae.rays_for(means,cal),ref)
                bias=means-truth_mean
                mse=np.sum((q-y[te])**2)
                dynamic=np.sum(((q-means)-(y[te]-truth_mean))**2)
                np.testing.assert_allclose(mse,dynamic+np.sum(bias**2),rtol=1e-7)
                stats.append(dict(mean_deg=e.mean(),equal_record_deg=np.mean([e[rec==i].mean() for i in np.unique(rec)]),
                                  no_returns_deg=e[~back].mean(),no_jumps_deg=e[~bad].mean(),fixed_deg=baseline.mean(),
                                  fixed_screen_deg=screen.mean(),model_record_mean_deg=frozen.mean(),
                                  bias_fraction_sse=np.sum(bias**2)/mse,within_record_x_corr=np.corrcoef((q-means)[:,0],(y[te]-truth_mean)[:,0])[0,1],
                                  within_record_y_corr=np.corrcoef((q-means)[:,1],(y[te]-truth_mean)[:,1])[0,1]))
            s=np.mean(scores,axis=0)
            for item in byrec:item[f'{size}_{arm}']=s[rec==item['record']].mean()
            out.append(dict(size=size,arm=arm,**{k:np.mean([q[k] for q in stats]) for k in stats[0]}))
    save('diagnostic_summary.csv',out);save('diagnostic_record.csv',byrec)
    sens=read(OUT/'sensitivity.csv');results=[]
    for c,t in dict.fromkeys((h['cal'],h['delay_ms']) for h in sens):
        row=dict(cal=c,delay_ms=t)
        for size,n in SIZES:
            for arm in ('scratch','post'):
                v=[float(h['deg']) for h in sens if (h['cal'],h['delay_ms'],h['size'],h['arm'])==(c,t,size,arm)]
                assert len(v)==3
                row[size+'_'+arm]=np.mean(v)
                if c=='28-31' and t=='0':
                    np.testing.assert_allclose(np.mean(v),next(h['mean_deg'] for h in out if (h['size'],h['arm'])==(size,arm)),atol=1e-4)
        results.append(row)
    save('calibration_tests.csv',results)
    print('All predictions, paired data, primary metrics, calibration and fixed reference checked.')
if __name__=='__main__':main()

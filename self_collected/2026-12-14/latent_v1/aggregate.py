"""Collect paired metrics. Select the checkpoint on real validation data only."""
from common import *
def get(name):
    with Path(name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
SEEDS=[42,43,44]
def rows(name):
    return [dict(seed=s,**x) for s in SEEDS for x in get(P/f'run{s}'/name)]
def main():
    report=P/'report';report.mkdir(exist_ok=True)
    quality=rows('quality.csv')
    hist=rows('history.csv')
    assert len(hist)==60
    checks=[]
    for s in SEEDS:
        f=P/f'run{s}'
        cfg=read(f/'config.json')
        for k,v in cfg['hashes'].items():assert sha((DATA if k.endswith('.npz') else P)/k)==v
        h=[q for q in hist if q['seed']==s]
        assert all(int(q['real_n'])==0 for q in h[:4]) and all(int(q['synthetic_n'])==0 for q in h[12:])
        assert (np.diff([float(q['real_fraction']) for q in h])>=0).all()
        best=min(h[12:],key=lambda q:float(q['val_deg']))
        checks.append(dict(seed=s,best_epoch=best['epoch'],val_deg=float(best['val_deg']),kappa_yaw=float(best['kappa_yaw']),
                    kappa_pitch=float(best['kappa_pitch']),path=f'run{s}/best.pt',sha256=sha(f/'best.pt')))
    savecsv(report/'checkpoints.csv',checks)
    best=min(checks,key=lambda q:q['val_deg'])
    dump(report/'selected_by_validation.json',best)
    savecsv(report/'curves.csv',hist)
    print('selection',best)
    metrics=rows('metrics.csv');per=rows('per_record.csv')
    summary=[]
    for split in ('val','late'):
        for method in dict.fromkeys(a['method'] for a in metrics):
            vals=np.array([float(q['mean_deg']) for q in metrics if q['method']==method and q['split']==split])
            assert len(vals)==3
            item=dict(split=split,method=method,deg=vals.mean(),sd=vals.std(ddof=1),seed42=vals[0],seed43=vals[1],seed44=vals[2])
            for name in ['p95_deg','median_deg','le5','over10']:
                item[name]=np.mean([float(q[name]) for q in metrics if q['method']==method and q['split']==split])
            summary.append(item)
    for seed in SEEDS:
        pred=np.loadtxt(P/f'run{seed}/predictions.csv',delimiter=',',skiprows=1)
        assert pred.shape==(12326,20) and np.isfinite(pred).all() and len(set(map(tuple,pred[:,:2])))==12326
        np.testing.assert_allclose(error(pred[:,4:6],pred[:,12:14]),pred[:,18],atol=4e-5)
        for split,part in [('late',pred[4977:]),('val',pred[:4977])]:
            for j,method in [(18,'causal'),(19,'previous')]:
                expected=next(float(m['mean_deg']) for m in metrics if m['split']==split and m['method']==method and m['seed']==seed)
                assert abs(part[:,j].mean()-expected)<1e-5
    savecsv(report/'summary.csv',summary)
    for name,t in [('metrics',metrics),('quality',quality),('per_record',per),('uncertainty',rows('uncertainty.csv'))]:savecsv(report/(name+'.csv'),t)
    byrec=[]
    for rec in VAL+TEST:
        r=dict(record=rec)
        for arm in ('previous','optical','personalized','causal_no_kappa','causal_fixed_sd','causal'):
            r[arm]=np.mean([float(q['mean_deg']) for q in per if int(q['record'])==rec and q['method']==arm])
        r['gain']=r['previous']-r['causal'];byrec.append(r)
    savecsv(report/'records.csv',byrec)
    sim=np.load(DATA/'synthetic.npz')
    xx,r,t,y=capture()
    counts=[]
    for key,a in [('train_real',xx[np.isin(r,TRAIN)]),('simulation',sim['X'])]:
        for k,w in enumerate((80,320)):
            x=a[:,k*2:k*2+2];v=x.sum((1,2,3));u=(x>0).sum((1,2,3))
            counts.append(dict(source=key,window_ms=w,n=len(x),q10=np.percentile(v,10),median=np.median(v),q90=np.percentile(v,90),
                               nonempty_channel_bins=np.median(u),positive_share=x[:,1].sum()/x.sum()))
    savecsv(report/'simulation_comparison.csv',counts)
    print('All archived outputs verified.')
if __name__=='__main__':main()

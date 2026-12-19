"""Re-score EBV, adaptation and equal-budget self training on identical held-out points."""
from fit import model,Data,S,D,torch,np,ae,json,device,hashlib,argparse
from pathlib import Path
import csv
OUT=D/'results'
OUT.mkdir(exist_ok=True)
def write(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def read_log(run):
    return [json.loads(x) for x in (D/run/'log.jsonl').read_text().splitlines()]
def history(run):
    logs=read_log(run)
    assert logs[-1]['complete']
    return [x for x in logs if x.get('epoch',0)>0]
def angles(a,b):
    a,b=ae.unit(a),ae.unit(b)
    e=ae.angles(a,b)
    np.testing.assert_allclose(e,2*np.rad2deg(np.arcsin(np.clip(np.linalg.norm(a-b,axis=1)/2,0,1))),atol=1e-8)
    return e
def yawpitch(r):
    r=ae.unit(r)
    return np.rad2deg(np.c_[np.arctan2(r[:,0],r[:,2]),-np.arctan2(r[:,1],np.hypot(r[:,0],r[:,2]))])
def score(seeds):
    d=Data('self')
    a=ae.load_records()
    ids,t,y,old,rec=a
    np.testing.assert_array_equal(y,d.y)
    idx=np.r_[d.va,d.late]
    def order(k):return [v['order'] for v in history(k)]
    assert order('matched')==order('fullrate')
    runs=['matched','fullrate']
    for seed in seeds:
        arms=[n+'_'+str(seed) for n in ('post_matched','post_fullrate','scratch')]
        assert order(arms[0])==order(arms[1])==order(arms[2])
        runs+=arms
    hist=[];pred={};ckinfo=[]
    for run in runs:
        log=history(run)
        hist+=log
        ck=torch.load(D/run/'best.pt',map_location='cpu',weights_only=True)
        assert ck['epoch']==min(log,key=lambda r:r['val_deg'])['epoch']
        m=model();m.load_state_dict(ck['state'],strict=True)
        if ck['init']:
            baseline=torch.load(D/ck['init']/'best.pt',weights_only=True,map_location='cpu')['state']
            assert all(not torch.equal(ck['state'][k],baseline[k]) for k in baseline if k.endswith('weight'))
        p=d.predict(m,idx)
        assert np.isfinite(p).all()
        pred[run]=p
        val=angles(ae.rays_for(p[:len(d.va)],d.cal),d.ref).mean()
        testval=ck['val_deg'] if run not in ('matched','fullrate') else read_log('post_'+run+'_'+str(seeds[0]))[1]['val_deg']
        np.testing.assert_allclose(val,testval,atol=2e-4)
        ckinfo.append(dict(run=run,epoch=ck['epoch'],val_at_source=ck['val_deg'],val_local=val,sha256=hashlib.sha256((D/run/'best.pt').read_bytes()).hexdigest()))
        print(run,'epoch',ck['epoch'],'local val',val,flush=True)
    write('epochs.csv',hist);write('checkpoints.csv',ckinfo)
    pred['prior_cnn']=old['masked_adapt'][idx]
    f=np.genfromtxt(S/'transfer/results_3407/predictions.csv',delimiter=',',names=True)
    np.testing.assert_array_equal(ids[idx],f['record']); np.testing.assert_array_equal(t[idx],f['t_us'])
    pred['prior_f500']=np.c_[f['finetuned_x'],f['finetuned_y']]
    summary=[];records=[];pairs=[];traces=[];sensitivity=[]
    cal=json.loads((S/'angular/temporary_calibration.json').read_text())
    for split,(cb,tb) in ae.SPLITS.items():
        j,_,screen,frm=ae.pair(rec,tb)
        np.testing.assert_array_equal(j,d.va if split=='val' else d.late)
        chosen=np.searchsorted(idx,j)
        assert np.array_equal(idx[chosen],j)
        ri=ids[j]
        rows={k:v[chosen] for k,v in pred.items()}
        fixed=y[ae.pair(rec,cb)[0]].astype(float).mean(0)
        rows['constant']=np.broadcast_to(fixed,(len(j),2)).copy()
        mapping=cal[split]['model']
        ref=ae.rays_for(y[j],mapping)
        tr=np.c_[ri,t[j],frm,y[j],yawpitch(ref),yawpitch(screen)]
        header=['record','t_us','frame','manual_x','manual_y','manual_yaw','manual_pitch','screen_yaw','screen_pitch']
        err={}
        for name,p in rows.items():
            ray=ae.rays_for(p,mapping)
            e=angles(ray,ref);s=angles(ray,screen);px=np.linalg.norm(p-y[j],axis=1)
            err[name]=e
            out=np.linalg.norm(p-mapping['sphere']['offset'],axis=1)>mapping['sphere']['scale']
            def metrics(sel):
                return dict(split=split,method=name,n=int(sel.sum()),**ae.stats(e[sel]),
                        screen_deg=s[sel].mean(),px=px[sel].mean(),le5_deg=(e[sel]<=5).mean(),outside=int(out[sel].sum()),
                        dx=(p[sel,0]-y[j[sel],0]).mean(),dy=(p[sel,1]-y[j[sel],1]).mean())
            summary.append(metrics(np.ones(len(j),dtype=bool)))
            for i in np.unique(ri):records.append(dict(record=i,**metrics(ri==i)))
            tr=np.c_[tr,p,yawpitch(ray),e,s,px]
            header.extend(name+'_'+k for k in ['x','y','yaw','pitch','pupil_deg','screen_deg','px'])
            print(split,name,round(e.mean(),4),round(s.mean(),4),round(px.mean(),4),flush=True)
        traces.append(tr)
        for seed in seeds:
            for typ in ['matched','fullrate']:
                post='post_'+typ+'_'+str(seed)
                for k in (typ,'scratch_'+str(seed),'post_'+('fullrate' if typ=='matched' else 'matched')+'_'+str(seed),'prior_cnn','prior_f500','constant'):
                    diff=err[k]-err[post]
                    per=np.array([diff[ri==i].mean() for i in np.unique(ri)])
                    pairs.append(dict(split=split,model=post,baseline=k,gain_deg=diff.mean(),gain_percent=100*diff.mean()/err[k].mean(),
                                      n_better=int((per>0).sum()),n_records=len(per),worst_change=per.min(),best_change=per.max()))
        for bounds,lag in [(cb,0),(cb,100),(cb,200),(cb,300),((cb[1]-1,cb[1]),0)]:
            m,_=ae.fit(rec,y,bounds,lag)
            a0=ae.rays_for(y[j],m)
            scores={k:angles(ae.rays_for(v,m),a0).mean() for k,v in rows.items()}
            sensitivity.append(dict(split=split,cal=f'{bounds[0]}-{bounds[1]}',assumed_ms=lag,**scores))
    write('summary.csv',summary);write('by_record.csv',records);write('paired.csv',pairs);write('sensitivity.csv',sensitivity)
    points=np.vstack(traces)
    assert len(points)==12326 and len(set(zip(points[:,0],points[:,1])))==len(points) and np.isfinite(points).all()
    np.savetxt(OUT/'predictions.csv',points,delimiter=',',fmt=['%d']*3+['%.7f']*(points.shape[1]-3),header=','.join(header),comments='')
    late={r['method']:r['mean_deg'] for r in summary if r['split']=='late'}
    np.testing.assert_allclose([late[k] for k in ['prior_cnn','prior_f500','constant']],[13.479154575,19.93605747,14.50960469],atol=.0001)
    print('Verified previous baselines, identical splits, paired training order, model updates, angles and prediction keys.')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',nargs='+',type=int,default=[42])
    score(ap.parse_args().seeds)

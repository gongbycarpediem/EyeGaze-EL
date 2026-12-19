"""Score only completed runs. Does not choose weights on the later evaluation records."""
from train_pairs import OUT,BASE,setup,filehash,model,torch,device,np,ae,json,SIZES,SEEDS,csv,S
from fit import D
def save(path,rows):
    with (OUT/path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def degrees(a,b):
    x=ae.angles(a,b)
    np.testing.assert_allclose(x,np.rad2deg(2*np.arcsin(np.clip(np.linalg.norm(ae.unit(a)-ae.unit(b),axis=1)/2,0,1))),atol=1e-7)
    return x
def orient(ray):
    u=ae.unit(ray)
    return np.rad2deg(np.c_[np.arctan2(u[:,0],u[:,2]),-np.arcsin(u[:,1])])
def main():
    assert len(list(OUT.glob('*/complete.json')))==18
    data,r=setup()
    ids,t,y,old,records=ae.load_records()
    np.testing.assert_array_equal(r,ids)
    np.testing.assert_allclose(data.y,y,atol=1e-6)
    cal=json.loads((S/'angular/temporary_calibration.json').read_text())
    eval_ids=np.r_[data.va,data.late]
    targets={}
    for tag,start,end in [('val',24,25),('late',32,40)]:
        ix,_,screen,frame=ae.pair(records,(start,end))
        np.testing.assert_array_equal(ix,data.va if tag=='val' else data.late)
        rays=ae.rays_for(y[ix],cal[tag]['model'])
        targets[tag]=(ix,screen,rays,frame)
    curves=[];rows=[];by_record=[];sensitivity=[];predictions=[]
    stats_keys=['deg','median_deg','p95_deg','px','le5','screen_deg','over10']
    order_check={}
    for seed in SEEDS:
        split=np.load(OUT/f'splits_{seed}.npz')
        np.testing.assert_array_equal(split['val'],data.va)
        np.testing.assert_array_equal(split['late'],data.late)
        assert set(split['half'])<set(split['two_thirds'])<set(split['three_quarters'])
        for name,n in SIZES:
            idx=split[name]
            assert len(np.unique(idx))==n and not np.intersect1d(r[idx],r[eval_ids]).size
            for arm in ['scratch','post']:
                key=f'{name}_{arm}_{seed}'
                folder=OUT/key
                history=[json.loads(x) for x in (folder/'history.jsonl').read_text().splitlines()]
                assert history[-1]['action']=='converged' and history[-1]['bad']==4
                assert sum(x['action']=='reduce' for x in history)==2
                assert len(history)>=13
                for h in history:
                    pair=(seed,name,h['epoch'])
                    assert order_check.setdefault(pair,h['order'])==h['order']
                curves.extend(history)
                ck=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
                assert ck['epoch']==min(history,key=lambda x:x['val_deg'])['epoch']
                assert (ck['size'],ck['n'],ck['seed'],ck['arm'])==(name,n,seed,arm)
                net=model();net.load_state_dict(ck['state'],strict=True)
                if arm=='post':
                    init=torch.load(BASE,weights_only=True,map_location='cpu')['state']
                    assert all(not torch.equal(ck['state'][k],init[k]) for k in init if k.endswith('weight'))
                train_px=float(np.linalg.norm(data.predict(net,idx)-y[idx],axis=1).mean())
                info=dict(size=name,n=n,seed=seed,arm=arm,best_epoch=ck['epoch'],stop_epoch=len(history),
                        train_px=train_px,first_val_deg=history[0]['val_deg'],sha256=filehash(folder/'best.pt'))
                pt=[]
                for tag,(j,screen,ref,frame) in targets.items():
                    p=data.predict(net,j);pred=ae.rays_for(p,cal[tag]['model'])
                    e=degrees(pred,ref);es=degrees(pred,screen);px=np.linalg.norm(p-y[j],axis=1)
                    assert np.isfinite(e).all() and np.isfinite(px).all()
                    if tag=='val':np.testing.assert_allclose(e.mean(),ck['val_deg'],atol=1e-4)
                    def report(m):
                        return dict(deg=e[m].mean(),median_deg=np.median(e[m]),p95_deg=np.percentile(e[m],95),px=px[m].mean(),
                                    le5=(e[m]<=5).mean(),screen_deg=es[m].mean(),over10=(e[m]>10).mean())
                    for k,v in report(np.ones(len(j),bool)).items():info[tag+'_'+k]=v
                    for rec in np.unique(r[j]):
                        keep=r[j]==rec
                        by_record.append(dict(size=name,arm=arm,seed=seed,split=tag,record=rec,n=int(keep.sum()),**report(keep)))
                    pt.append(np.c_[p,orient(pred),e,es,px])
                    if tag=='late':
                        for cb,lag in [((28,31),0),((28,31),100),((28,31),200),((28,31),300),((30,31),0)]:
                            q,_=ae.fit(records,y,cb,lag)
                            score=degrees(ae.rays_for(p,q),ae.rays_for(y[j],q)).mean()
                            sensitivity.append(dict(size=name,arm=arm,seed=seed,cal=f'{cb[0]}-{cb[1]}',delay_ms=lag,deg=score))
                predictions.append((key,np.vstack(pt)))
                rows.append(info)
                print(key,ck['epoch'],len(history),round(info['val_deg'],3),round(info['late_deg'],3),flush=True)
    save('runs.csv',rows);save('per_record.csv',by_record);save('curves.csv',curves);save('sensitivity.csv',sensitivity)
    header=['record','t_us','frame','manual_x','manual_y','manual_yaw','manual_pitch','screen_yaw','screen_pitch']
    out=np.vstack([np.c_[r[ix],t[ix],frame,y[ix],orient(ref),orient(screen)] for ix,screen,ref,frame in targets.values()])
    for k,a in predictions:
        out=np.c_[out,a]
        header.extend(k+'_'+v for v in ['x','y','yaw','pitch','deg','screen_deg','px'])
    assert len(set(zip(out[:,0],out[:,1])))==len(out)==9897
    np.savetxt(OUT/'predictions.csv',out,fmt=['%d']*3+['%.7f']*(len(header)-3),delimiter=',',header=','.join(header),comments='')
    keys=['train_px','first_val_deg','best_epoch','stop_epoch']+[s+'_'+k for s in ('late','val') for k in stats_keys]
    summary=[];record_means=[];pairs=[]
    for size,n in SIZES:
        for arm in ['scratch','post']:
            part=[x for x in rows if x['size']==size and x['arm']==arm]
            item=dict(size=size,n=n,arm=arm)
            for k in keys:
                v=[x[k] for x in part]
                item[k]=np.mean(v)
                if k in ('late_deg','val_deg'):
                    item[k+'_sd']=np.std(v,ddof=1);item[k+'_min']=min(v);item[k+'_max']=max(v)
            summary.append(item)
            for rec in range(32,41):
                vals=[x['deg'] for x in by_record if x['size']==size and x['arm']==arm and x['record']==rec]
                record_means.append(dict(size=size,arm=arm,record=rec,deg=np.mean(vals)))
    def compare(a,b):
        def val(rows,sizearm,cond,v):return next(x['late_deg' if cond=='seed' else 'deg'] for x in rows if (x['size'],x['arm'])==sizearm and x[cond]==v)
        gain=np.array([val(rows,a,'seed',s)-val(rows,b,'seed',s) for s in SEEDS])
        recs=np.array([val(record_means,a,'record',i)-val(record_means,b,'record',i) for i in range(32,41)])
        pairs.append(dict(start='_'.join(a),end='_'.join(b),mean_gain_deg=gain.mean(),seeds_better=int((gain>0).sum()),records_better=int((recs>0).sum()),
                          gain42=gain[0],gain43=gain[1],gain44=gain[2]))
    for size,n in SIZES:compare((size,'scratch'),(size,'post'))
    for arm in ['scratch','post']:
        for i,j in [(0,1),(1,2),(0,2)]:compare((SIZES[i][0],arm),(SIZES[j][0],arm))
    save('summary.csv',summary);save('record_means.csv',record_means);save('differences.csv',pairs)
    print('All 18 fits verified, validation-only checkpoint selection and disjoint assessment records.')
if __name__=='__main__':main()

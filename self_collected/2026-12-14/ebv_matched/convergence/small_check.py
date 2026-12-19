"""Use the old 024-027 validation boundary only with models that never trained on 026-027."""
from evaluate_pairs import S,OUT,D,SEEDS,csv,save,np,torch,json,ae,model,degrees,filehash
from fit import Data
import quantity
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
    ds=Data('self')
    r,t,y,_,records=ae.load_records()
    val=ds.va;late=ds.late
    assert len(val)==4977 and len(late)==7349
    old=read(D/'quantity/runs.csv')
    models=json.loads((S/'angular/temporary_calibration.json').read_text())
    alts={'val':models['val']['model']}
    for i in (20,22):alts[f'val_cal{i}_{i+1}']=ae.fit(records,y,(i,i+1),0)[0]
    ref={k:ae.rays_for(y[val],m) for k,m in alts.items()}
    cal=models['late']['model'];lr=ae.rays_for(y[late],cal)
    rows=[];summary=[];byrec=[]
    output={'val':val,'late':late,'record':r[np.r_[val,late]],'t_us':t[np.r_[val,late]]}
    for n in (8,14,27):
        for seed in SEEDS:
            row=next(v for v in old if int(v['n'])==n and int(v['seed'])==seed)
            rec=quantity.subset(seed)[n]
            np.testing.assert_array_equal(rec,list(map(int,row['record_ids'].split())))
            ix=np.flatnonzero(np.isin(r,rec))
            assert len(ix)==int(row['train_queries']) and set(ix)<=set(ds.tr)
            assert not np.intersect1d(r[ix],r[np.r_[val,late]]).size
            p=D/'quantity'/f'n{n}_{seed}.pt' if n!=27 else D/f'scratch_{seed}'/'best.pt'
            ck=torch.load(p,map_location='cpu',weights_only=True)
            assert ck['epoch']==int(row['epoch']) and ck['seed']==seed
            if n==27:
                logs=[json.loads(s) for s in (p.parent/'log.jsonl').read_text().splitlines()]
                history=[v for v in logs if 'epoch' in v and v['epoch']>0]
            else:
                history=[v for v in read(D/'quantity/log.csv') if int(v['n'])==n and int(v['seed'])==seed]
            assert len(history)==12 and ck['epoch']==int(min(history,key=lambda v:float(v['val_deg']))['epoch'])
            net=model();net.load_state_dict(ck['state'])
            v=ds.predict(net,val);l=ds.predict(net,late)
            output[f'n{n}_{seed}']=np.vstack([v,l])
            scores={k:degrees(ae.rays_for(v,m),ref[k]) for k,m in alts.items()}
            scores['late']=degrees(ae.rays_for(l,cal),lr)
            for k in ('val','late'):
                assert abs(scores[k].mean()-float(row[k+'_deg']))<1e-4
                split=val if k=='val' else late
                for i in np.unique(r[split]):
                    mask=r[split]==i
                    byrec.append(dict(n=n,seed=seed,split=k,record=i,points=int(mask.sum()),deg=scores[k][mask].mean()))
            rows.append(dict(n=n,seed=seed,train_queries=len(ix),epoch=ck['epoch'],**{k+'_deg':e.mean() for k,e in scores.items()},
                             val_px=np.linalg.norm(v-y[val],axis=1).mean(),late_px=np.linalg.norm(l-y[late],axis=1).mean(),source=p.relative_to(D).as_posix(),sha256=filehash(p)))
        block=rows[-3:]
        m=dict(records=n,min_n=min(v['train_queries'] for v in block),max_n=max(v['train_queries'] for v in block))
        for key in ('val_deg','val_cal20_21_deg','val_cal22_23_deg','late_deg','val_px','late_px'):
            vals=[row[key] for row in block]
            m[key]=np.mean(vals)
            if key in ['val_deg','late_deg']:m[key+'_sd']=np.std(vals,ddof=1)
        print(m,flush=True)
        summary.append(m)
    save('small_runs.csv',rows);save('small_summary.csv',summary);save('small_by_record.csv',byrec)
    np.savez_compressed(OUT/'small_predictions.npz',**output)
    print('9 original-split models verified. Alternate calibrations reuse identical pixel predictions.')
if __name__=='__main__':main()

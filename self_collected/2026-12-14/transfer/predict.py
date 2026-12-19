"""Evaluate locked F500 snapshots, untrained on self for 'before', on common support."""
from transfer import HERE, ROOT, Samples, new_model, filehash, base_file, ae, torch, np, argparse, json
import csv

def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

def yaw_pitch(r):
    r=np.asarray(r,dtype=np.float64)
    return np.degrees(np.c_[np.arctan2(r[:,0],r[:,2]),np.arctan2(-r[:,1],np.hypot(r[:,0],r[:,2]))])

def score(seed,device,batch):
    dst=HERE/f'results_{seed}'
    dst.mkdir(exist_ok=True)
    d=Samples(device,batch)
    ids,t,y,old,records=ae.load_records()
    np.testing.assert_array_equal(ids,d.ids)
    np.testing.assert_array_equal(t,d.ticks)
    np.testing.assert_array_equal(y,d.y)
    idx=np.r_[d.val,d.late]
    predictions={}
    epochs={}
    for arm,name in [('before','before'),('ebv','finetuned'),('scratch','scratch')]:
        net=new_model(seed,'ebv' if arm=='before' else 'scratch')
        path=HERE/f'{"ebv" if arm=="before" else arm}_{seed}'
        log=[json.loads(line) for line in (path/'train.jsonl').read_text().splitlines()]
        assert log[-1]['done']
        if arm=='before':
            assert log[0]['source_sha256']==filehash(base_file(seed))
            epochs[name]=0
            value=log[1]['val_deg']
        else:
            ck=torch.load(path/'best.pt',map_location='cpu',weights_only=True)
            assert (ck['seed'],ck['init'])==(seed,arm)
            net.load_state_dict(ck['state'],strict=True)
            epochs[name]=ck['epoch']
            value=ck['val_deg']
            assert value==log[-1]['best_val_deg']
        p=d.predict(net.to(device),idx)
        e=ae.angles(d.map(p[:len(d.val)],'val'),d.ref).mean()
        assert abs(e-value)<.001,(e,value)
        predictions[name]=p
        print(name,'val',e,flush=True)
    predictions['previous_cnn']=old['masked_adapt'][idx]
    epochs['previous_cnn']=7
    q=0; rows=[];by_rec=[];points=[]
    for split,(cal,test) in ae.SPLITS.items():
        j,_,screen,frame=ae.pair(records,test)
        np.testing.assert_array_equal(j,idx[q:q+len(j)])
        r=ids[j]
        ref=d.map(y[j],split)
        cidx=ae.pair(records,cal)[0]
        fixed=y[cidx].astype(float).mean(0)
        truth=yaw_pitch(ref);stim=yaw_pitch(screen)
        sample=np.c_[ids[j],t[j],frame,y[j],truth,stim]
        columns=['record','t_us','frame','manual_x','manual_y','manual_yaw','manual_pitch','screen_yaw','screen_pitch']
        cases={n:v[q:q+len(j)] for n,v in predictions.items()}
        cases['fixed']=np.broadcast_to(fixed,y[j].shape).copy()
        for name,xy in cases.items():
            ray=d.map(xy,split)
            ang=ae.angles(ray,ref);se=ae.angles(ray,screen);px=np.linalg.norm(xy-y[j],axis=1)
            outside=np.linalg.norm(xy-d.cal[split]['model']['sphere']['offset'],axis=1)>d.cal[split]['model']['sphere']['scale']
            sample=np.c_[sample,xy,yaw_pitch(ray),ang,se,px]
            columns +=[name+'_'+f for f in ('x','y','yaw','pitch','pupil_deg','screen_deg','px')]
            def metrics(m):
                return dict(seed=seed,split=split,model=name,epoch=epochs.get(name,0),n=int(m.sum()),**ae.stats(ang[m]),
                        screen_mean_deg=se[m].mean(),px=px[m].mean(),within_5deg=(ang[m]<=5).mean(),outside=int(outside[m].sum()))
            rows.append(metrics(np.ones(len(j),bool)))
            for rec in np.unique(r):by_rec.append(dict(record=int(rec),**metrics(r==rec)))
            print(split,name,round(ang.mean(),4),round(se.mean(),4),round(px.mean(),4),flush=True)
        assert np.isfinite(sample).all()
        points.append(sample)
        q+=len(j)
    assert q==12326
    out=np.vstack(points)
    np.savetxt(dst/'predictions.csv',out,fmt=['%d']*3+['%.7f']*(len(columns)-3),delimiter=',',header=','.join(columns),comments='')
    write(dst/'scores.csv',rows)
    write(dst/'by_record.csv',by_rec)
    # Check consistency with previously reported scores from the exact same support.
    with (ROOT/'angular/summary.csv').open(encoding='utf-8-sig') as f:
        shared={(v['split'],v['mode']):float(v['mean_deg']) for v in csv.DictReader(f)}
    for row in rows:
        match={'previous_cnn':'masked_adapt','fixed':'cal_mean'}.get(row['model'])
        if match:assert abs(shared[(row['split'],match)]-row['mean_deg'])<1e-6

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=3407)
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--batch',type=int,default=32)
    a=ap.parse_args()
    score(a.seed,a.device,a.batch)

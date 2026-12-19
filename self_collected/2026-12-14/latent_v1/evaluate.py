"""Real records only. All decisions are fixed before calling this script."""
import argparse
from common import *
from model import Gaze,predict,track,torch
def evaluate(folder):
    assert (folder/'complete.json').is_file()
    cfg=read(folder/'config.json')
    assert cfg['test']==list(TEST) and set(TEST).isdisjoint(cfg['train_real']+cfg['validation'])
    with (folder/'history.csv').open(encoding='utf-8-sig') as f:hist=list(csv.DictReader(f))
    chk=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    assert chk['stats']['epoch']==int(min((h for h in hist if int(h['synthetic_n'])==0),key=lambda h:float(h['val_deg']))['epoch'])
    net=Gaze(chk['count']);net.load_state_dict(chk['state'])
    base=Gaze(chk['count'])
    baseline='scratch_'+str(cfg['seed'])
    baseck=torch.load(S/'ebv_matched'/baseline/'best.pt',map_location='cpu',weights_only=True)
    base.backbone.load_state_dict(baseck['state'],strict=True)
    torch.set_num_threads(5)
    x,r,t,y=capture();cs=cams(r,y)
    rows=[];per=[];bins=[];exports=[];grad=[]
    with (S/'ebv_matched/results/summary.csv').open(encoding='utf-8-sig') as f:
        old={row['split']:float(row['mean_deg']) for row in csv.DictReader(f) if row['method']==baseline}
    for split,recs,n in [('val',VAL,4977),('late',TEST,7349)]:
        idx=np.flatnonzero(np.isin(r,recs));rr=r[idx];tt=t[idx];c=cs[idx]
        assert len(idx)==n and len(set(zip(rr,tt)))==n
        u=np.full(n,chk['subjects'][1])
        # No evaluation target or reference has entered net/track.
        before=predict(base,x[idx],c,u,'cpu');o=predict(net,x[idx],c,u,'cpu')
        g=track(tt,rr,o['gaze'],o['sd'],o['blink'],c)
        no_bias=track(tt,rr,o['optical'],o['sd'],o['blink'],c)
        fixed=track(tt,rr,o['gaze'],np.full_like(o['sd'],4.),o['blink'],c)
        ref=optical(y[idx].astype(float),c)
        methods=dict(previous=before['optical'],optical=o['optical'],personalized=o['gaze'],
                     causal_no_kappa=no_bias,causal_fixed_sd=fixed,causal=g)
        for name,q in methods.items():
            e=error(q,ref)
            assert np.isfinite(e).all() and len(e)==n
            if name=='previous':assert abs(e.mean()-old[split])<.002,(e.mean(),old[split])
            if name=='causal' and split=='val':assert abs(e.mean()-chk['stats']['val_deg'])<.003
            def details(m):
                return dict(split=split,method=name,n=int(m.sum()),mean_deg=e[m].mean(),median_deg=np.median(e[m]),
                            p95_deg=np.percentile(e[m],95),le5=np.mean(e[m]<=5),over10=np.mean(e[m]>10))
            rows.append(details(np.ones(n,bool)))
            for k in recs:per.append(dict(record=k,**details(rr==k)))
        px=np.linalg.norm(o['center']-y[idx],axis=1)
        sd=o['sd'];u2=np.linalg.norm(sd,axis=1)
        energy=((o['center']-y[idx])/sd)**2
        for b,m in enumerate(np.array_split(np.argsort(u2),4)):
            bins.append(dict(split=split,uncertainty_quartile=b+1,n=len(m),mean_sd_norm_px=u2[m].mean(),mean_px=px[m].mean(),mean_deg=error(g[m],ref[m]).mean()))
        grad.append(dict(split=split,mean_px=px.mean(),old_px=np.linalg.norm(before['center']-y[idx],axis=1).mean(),
            coverage_95_ellipse=np.mean(energy.sum(1)<=5.991465),mean_sd_px=sd.mean(),blink_ge_065=int(np.sum(o['blink']>=.65)),
            off_ge_05=int(np.sum(o['off']>=.5)),n=n))
        exports.append(np.c_[rr,tt,y[idx],ref,o['center'],o['optical'],o['gaze'],g,sd,o['blink'],o['off'],error(g,ref),error(before['optical'],ref)])
    savecsv(folder/'metrics.csv',rows);savecsv(folder/'per_record.csv',per)
    savecsv(folder/'quality.csv',grad);savecsv(folder/'uncertainty.csv',bins)
    np.savetxt(folder/'predictions.csv',np.vstack(exports),delimiter=',',fmt=['%d','%d']+['%.7f']*18,
       header='record,t_us,manual_x,manual_y,reference_yaw,reference_pitch,pred_x,pred_y,optical_yaw,optical_pitch,personal_yaw,personal_pitch,causal_yaw,causal_pitch,sigma_x_px,sigma_y_px,blink_p,off_p,causal_deg,previous_deg',comments='')
    print('real measurements',[(a['split'],a['method'],round(a['mean_deg'],4)) for a in rows])
    print('quality',grad)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='run42')
    evaluate(P/p.parse_args().name)

"""Train-only quality screening, with a count- and recording-matched random removal control."""
import quantity as q
from fit import D,S,Data,model,torch,np,ae,json,device,BATCH
import zipfile,csv
P=D/'quantity'
P.mkdir(exist_ok=True)
def get_flags():
    data=np.load(S/'filtered.npz')
    r,u,y=data['I'],data['T'],data['Y'].astype(float)
    dt=np.diff(u)
    dist=np.linalg.norm(np.diff(y,axis=0),axis=1)
    jump=(dt>0)&(dt<=10000)&(dist>3.00001)&(r[1:]==r[:-1])
    touch=np.r_[False,jump]|np.r_[jump,False]
    back=np.r_[False,jump[1:]&jump[:-1]&(np.linalg.norm(y[:-2]-y[2:],axis=1)<=1.00001),False]
    summaries=[];examples=[]
    with zipfile.ZipFile(S/'archives/success.zip') as z:
        for i in range(1,41):
            rec=np.flatnonzero(r==i)
            split='train' if i<=23 or 28<=i<=31 else ('val' if i<=27 else 'late')
            raw=np.loadtxt(z.open(f'success/record_{i:03d}/events_manual_pupil_sliding.csv'),delimiter=',',skiprows=1)
            a=np.searchsorted(raw[:,1],u[rec])
            np.testing.assert_array_equal(raw[a,1],u[rec]);np.testing.assert_allclose(raw[a,4:6],y[rec],atol=1e-5)
            summaries.append(dict(record=i,split=split,n=len(rec),events=int(jump[rec[:-1]].sum()),touch=int(touch[rec].sum()),return_count=int(back[rec].sum())))
            for pos in np.flatnonzero(back[rec]):
                j=rec[pos]
                examples.append(dict(record=i,split=split,frame=int(raw[a[pos],0]),t_us=int(u[j]),prev_us=int(u[j-1]),next_us=int(u[j+1]),
                    x0=round(y[j-1,0],2),y0=round(y[j-1,1],2),x1=round(y[j,0],2),y1=round(y[j,1],2),x2=round(y[j+1,0],2),y2=round(y[j+1,1],2),
                    step1_px=round(dist[j-1],3),step2_px=round(dist[j],3)))
    q.save('label_flags',summaries);q.save('review_points',sorted(examples,key=lambda r:-r['step1_px']))
    return r,touch

def main():
    r,touch=get_flags()
    q.logs=[];runs=[];per=[]
    d=Data('self')
    cal=json.loads((S/'angular/temporary_calibration.json').read_text())['late']['model']
    ref=ae.rays_for(d.y[d.late],cal)
    labels=torch.zeros((len(r),1024),device=device)
    for i in range(0,len(d.tr),BATCH):
        j=torch.as_tensor(d.tr[i:i+BATCH],device=device)
        labels[j]=(-((d.g[None]-d.Y[j,None])**2).sum(-1)/18).softmax(1)
    keep=d.tr[~touch[d.tr]]
    assert len(keep)==27880
    for seed in [42,43,44]:
        rng=np.random.default_rng(400+seed)
        random=np.sort(np.concatenate([rng.choice(d.tr[r[d.tr]==i],np.sum(r[keep]==i),replace=False) for i in np.unique(r[d.tr])]))
        np.testing.assert_array_equal(r[random],r[keep])
        for name,ix in [('filtered',keep),('random',random)]:
            f=q.train(d,ix,seed,name,labels)
            net=model()
            ck=torch.load(f,map_location=device,weights_only=True)
            net.load_state_dict(ck['state'],strict=True)
            assert abs(ck['val_deg']-d.score(net)['val_deg'])<1e-4
            p=d.predict(net,d.late)
            e=ae.angles(ae.rays_for(p,cal),ref)
            px=np.linalg.norm(p-d.y[d.late],axis=1)
            row=dict(arm=name,seed=seed,train_queries=len(ix),epoch=ck['epoch'],val_deg=ck['val_deg'],val_px=ck['val_px'],
                     late_deg=e.mean(),late_median=np.median(e),late_px=px.mean())
            runs.append(row);print(row,flush=True)
            for k in range(32,41):
                m=r[d.late]==k
                per.append(dict(arm=name,seed=seed,record=k,deg=e[m].mean(),px=px[m].mean()))
            q.save('quality_runs',runs);q.save('quality_records',per);q.save('quality_log',q.logs)
            np.savez(P/f'{name}_{seed}.npz',late=p,train_indices=ix)
if __name__=='__main__':main()

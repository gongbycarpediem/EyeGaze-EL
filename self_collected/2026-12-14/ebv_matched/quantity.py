"""Fixed-update learning curve on the original self-capture splits, scratch CNN."""
from fit import D,S,Data,model,torch,np,ae,json,device,BATCH
import csv,time
P=D/'quantity'
P.mkdir(exist_ok=True)
def subset(seed):
    rng=np.random.default_rng(seed+951)
    groups=[rng.permutation(z) for z in ([1],range(2,8),range(8,24),range(28,32))]
    return {n:np.sort(np.concatenate([z[:k] for z,k in zip(groups,keep)])) for n,keep in [
        (8,[1,2,4,1]),(14,[1,3,8,2]),(27,[1,6,16,4])]}
def save(name,rows):
    if not rows:return
    with open(P/(name+'.csv'),'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def train(d,idx,seed,n,labels):
    torch.manual_seed(seed)
    net=model()
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    gen=torch.Generator(device='cpu').manual_seed(seed)
    best=np.inf
    fn=P/f'n{n}_{seed}.pt'
    for ep in range(1,13):
        if ep==10:opt.param_groups[0]['lr']=.0008
        # Same number of sample presentations and optimizer updates as full set.
        order=np.concatenate([idx[torch.randperm(len(idx),generator=gen).numpy()] for _ in range((len(d.tr)+len(idx)-1)//len(idx))])[:len(d.tr)]
        assert len(order)==30922 and len(np.unique(order))==len(idx)
        net.train()
        for i in range(0,len(order),BATCH):
            j=order[i:i+BATCH]; x=d.get(j);target=labels[torch.as_tensor(j,device=device)]
            opt.zero_grad(set_to_none=True)
            loss=-(target*net(x).log_softmax(1)).sum(1).mean()
            loss.backward()
            opt.step()
        v=d.score(net)
        logs.append(dict(seed=seed,n=n,epoch=ep,**v))
        if v['val_deg']<best:
            best=v['val_deg']
            torch.save(dict(seed=seed,epoch=ep,n=n,state=net.state_dict(),**v),fn)
        if ep in (1,6,12):print(n,seed,ep,best,flush=True)
    return fn
def run():
    global logs
    logs=[];rows=[];per=[]
    d=Data('self')
    ids=np.load(S/'filtered.npz')['I']
    cal=json.loads((S/'angular/temporary_calibration.json').read_text())['late']['model']
    ref=ae.rays_for(d.y[d.late],cal)
    labels=torch.zeros((len(ids),1024),device=device)
    for i in range(0,len(d.tr),BATCH):
        j=torch.as_tensor(d.tr[i:i+BATCH],device=device)
        labels[j]=(-((d.g[None]-d.Y[j,None])**2).sum(-1)/18).softmax(1)
    for seed in [42,43,44]:
        sets=subset(seed)
        assert set(sets[8])<set(sets[14])<set(sets[27])
        for n in [27,8,14]:
            ix=np.flatnonzero(np.isin(ids,sets[n]))
            assert set(ix)<=set(d.tr)
            if n==27:
                np.testing.assert_array_equal(ix,d.tr)
                f=D/f'scratch_{seed}/best.pt'
            else:
                f=train(d,ix,seed,n,labels)
            net=model()
            ck=torch.load(f,map_location=device,weights_only=True)
            net.load_state_dict(ck['state'],strict=True)
            assert abs(d.score(net)['val_deg']-ck['val_deg'])<1e-4
            p=d.predict(net,d.late)
            e=ae.angles(ae.rays_for(p,cal),ref)
            px=np.linalg.norm(p-d.y[d.late],axis=1)
            if n==27:
                with open(D/'results/summary.csv',encoding='utf-8-sig') as stream:
                    old=next(a for a in csv.DictReader(stream) if a['split']=='late' and a['method']==f'scratch_{seed}')
                assert abs(float(old['mean_deg'])-e.mean())<1e-4
            row=dict(n=n,seed=seed,train_queries=len(ix),epoch=ck['epoch'],val_deg=ck['val_deg'],val_px=ck['val_px'],
                     late_deg=e.mean(),late_median=np.median(e),late_px=px.mean(),record_ids=' '.join(str(i) for i in sets[n]))
            rows.append(row);print(row,flush=True)
            for k in range(32,41):
                m=ids[d.late]==k
                per.append(dict(n=n,seed=seed,record=k,deg=e[m].mean(),px=px[m].mean()))
            save('runs',rows);save('by_record',per);save('log',logs)
            np.save(P/f'late_{n}_{seed}.npy',p)
    for n in [8,14,27]:
        print(n,[(k,round(float(np.mean([x[k] for x in rows if x['n']==n])),4)) for k in ['val_deg','late_deg','val_px','late_px']])
if __name__=='__main__':run()

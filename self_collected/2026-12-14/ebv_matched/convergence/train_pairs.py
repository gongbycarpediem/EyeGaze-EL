"""Nested self-capture learning curves. No evaluation split access during model selection."""
from pathlib import Path
import sys,csv,math,time,hashlib,json
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from fit import D,S,Data,model,torch,np,ae,BATCH,device
def filehash(p):return hashlib.sha256(p.read_bytes()).hexdigest()

SIZES=[('half',21624),('two_thirds',28832),('three_quarters',32436)]
SEEDS=[42,43,44]
BASE=D/'fullrate/best.pt'
assert filehash(BASE)=='d95b5ec4bb2be67254ac5e279537e66915bc5e353dec0e1f8910e0dd58cf9940'
PATIENCE=4
DELTA=.01
RATES=[.003,.0008,.0002]

def setup():
    a=np.load(S/'filtered.npz')
    ids=a['I']
    assert len(ids)==43248
    d=Data('self')
    d.va=np.flatnonzero(np.isin(ids,[24,25]))
    d.ref=ae.rays_for(d.y[d.va],d.cal)
    d.users=np.ones(len(d.va),dtype=int)
    d.ok=np.ones(len(d.va),bool)
    assert len(d.va)==2548 and len(d.late)==7349
    return d,ids

def splits(r,seed):
    rng=np.random.default_rng(99132+seed)
    groups=[[1],list(range(2,8)),[*range(8,24),26,27],list(range(28,32))]
    pool=[]
    for group in groups:
        blocks=[]
        for rec in rng.permutation(group):
            seq=np.flatnonzero(r==rec)
            if rng.random()<.5: seq=seq[::-1]
            blocks.append(seq)
        pool.append(np.concatenate(blocks))
    assert len(np.unique(np.concatenate(pool)))==sum(map(len,pool))==33351
    assert not np.isin(r[np.concatenate(pool)],[24,25,*range(32,41)]).any()
    out={}
    for name,n in SIZES:
        quota=np.array([len(g) for g in pool])*n/33351
        k=np.floor(quota).astype('i8')
        k[np.argsort(k-quota)[:n-sum(k)]]+=1
        out[name]=np.sort(np.concatenate([g[:take] for g,take in zip(pool,k)]))
        assert len(out[name])==n
    assert set(out['half'])<set(out['two_thirds'])<set(out['three_quarters'])
    return out

def run(d,ix,seed,size,arm):
    path=OUT/f'{size}_{arm}_{seed}'
    path.mkdir(exist_ok=True)
    if (path/'complete.json').exists():
        assert (path/'best.pt').is_file()
        return
    torch.manual_seed(seed)
    net=model()
    if arm=='post':
        w=torch.load(BASE,map_location=device,weights_only=True)
        net.load_state_dict(w['state'],strict=True)
    gen=torch.Generator(device='cpu').manual_seed(seed)
    def adam(rate):return torch.optim.AdamW(net.parameters(),lr=rate)
    opt=adam(RATES[0])
    log=path/'history.jsonl';log.write_text('')
    best=marker=math.inf;bad=stage=epoch=0;started=time.monotonic()
    while True:
        epoch+=1
        net.train();loss_sum=torch.zeros((),device=device)
        order=ix[torch.randperm(len(ix),generator=gen).numpy()]
        for start in range(0,len(order),BATCH):
            j=torch.as_tensor(order[start:start+BATCH],device=device)
            x=d.get(j)
            target=(-((d.g[None]-d.Y[j,None])**2).sum(-1)/18).softmax(1)
            opt.zero_grad(set_to_none=True)
            loss=-(target*net(x).log_softmax(1)).sum(1).mean()
            loss.backward();opt.step()
            loss_sum+=loss.detach()*len(j)
        v=d.score(net);value=v['val_deg']
        row=dict(seed=seed,size=size,n=len(ix),arm=arm,epoch=epoch,lr=RATES[stage],train_loss=float(loss_sum)/len(order),
            **v,elapsed_s=round(time.monotonic()-started,2),order=hashlib.sha256(order.tobytes()).hexdigest()[:16])
        assert math.isfinite(value) and math.isfinite(row['train_loss'])
        if value<best:
            best=value;best_ep=epoch
            torch.save(dict(**row,state=net.state_dict()),path/'next.pt')
            (path/'next.pt').replace(path/'best.pt')
        if value<marker-DELTA:marker=value;bad=0
        else:bad+=1
        done=bad>=PATIENCE and stage==len(RATES)-1
        row.update(bad=bad,best=best,best_epoch=best_ep,action='converged' if done else ('reduce' if bad>=PATIENCE else 'continue'))
        with log.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        if epoch%5==0 or bad>=PATIENCE:
            print(size,arm,seed,'epoch',epoch,'action',row['action'],'best',round(best,4),'sec',row['elapsed_s'],flush=True)
        if done:
            (path/'complete.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
            return
        if bad>=PATIENCE:
            stage+=1;bad=0;marker=best
            net.load_state_dict(torch.load(path/'best.pt',map_location=device,weights_only=True)['state'])
            opt=adam(RATES[stage])

def main():
    d,r=setup()
    manifest=[]
    for seed in SEEDS:
        choice=splits(r,seed)
        np.savez(OUT/f'splits_{seed}.npz',**choice,val=d.va,late=d.late)
        for name,ix in choice.items():
            for rec in np.unique(r[ix]):
                jj=ix[r[ix]==rec]
                assert np.all(np.diff(jj)==1)
                manifest.append(dict(seed=seed,size=name,record=int(rec),n=len(jj),first_index=int(jj[0]),last_index=int(jj[-1])))
    with (OUT/'train_segments.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=manifest[0]);w.writeheader();w.writerows(manifest)
    for seed in SEEDS:
        for name,ix in splits(r,seed).items():
            for arm in ['scratch','post']:run(d,ix,seed,name,arm)
    print('all training complete',flush=True)
if __name__=='__main__':main()

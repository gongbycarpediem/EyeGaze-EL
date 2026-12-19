"""Supplementary scratch-only test of a single training-label screen with a matched random control."""
from pathlib import Path
import csv,json,hashlib
import train_pairs as tp
from train_pairs import np,torch,ae,model,setup,SEEDS,S
from evaluate_pairs import degrees
import label_check
ROOT=Path(__file__).resolve().parent
A=ROOT/'audit'
N=28832

def read(n):
    with (A/f'{n}.csv').open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(n,rows):
    with (A/f'{n}.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def status(i):return 'late' if i>=32 else ('val' if i in (24,25) else 'pool')

def run():
    assert len(list(ROOT.glob('*/complete.json')))==18
    A.mkdir(exist_ok=True)
    label_check.q.P=A
    raw,touch=label_check.get_flags()
    d,r=setup()
    np.testing.assert_array_equal(r,raw)
    for name in ('label_flags','review_points'):
        rows=read(name)
        for row in rows:row['split']=status(int(row['record']))
        save(name,rows)
    pool=np.flatnonzero(~np.isin(r,[24,25,*range(32,41)]))
    assert len(pool)==33351
    ids=np.unique(r[pool])
    usable=pool[~touch[pool]]
    assert len(usable)>=N
    available=np.array([np.sum(r[usable]==i) for i in ids])
    quota=available*N/len(usable)
    k=np.floor(quota).astype('i8')
    k[np.argsort(k-quota)[:N-sum(k)]]+=1
    assert np.all(k<=available) and k.sum()==N
    save('quotas',[dict(record=int(i),pool=int(np.sum(r[pool]==i)),eligible=int(n),quota=int(z)) for i,n,z in zip(ids,available,k)])
    y=np.load(S/'filtered.npz')
    dt=np.diff(y['T'])
    pair=(dt>0)&(dt<=10000)&(r[1:]==r[:-1])&(np.linalg.norm(np.diff(y['Y'].astype(float),axis=0),axis=1)>3.00001)
    back=np.r_[False,pair[1:]&pair[:-1]&(np.linalg.norm(y['Y'][:-2].astype(float)-y['Y'][2:],axis=1)<=1.00001),False]
    np.testing.assert_array_equal(touch,np.r_[False,pair]|np.r_[pair,False])
    assert np.sum(back)==len(read('review_points'))
    np.savez(A/'flags.npz',touch=touch,back=back)
    tp.OUT=A
    groups={}
    counts=[]
    for seed in SEEDS:
        rng=np.random.default_rng(81700+seed)
        sets=[rng.permutation(pool[r[pool]==i]) for i in ids]
        a=np.sort(np.concatenate([v[~touch[v]][:z] for v,z in zip(sets,k)]))
        b=np.sort(np.concatenate([v[:z] for v,z in zip(sets,k)]))
        np.testing.assert_array_equal(r[a],r[b])
        assert len(a)==len(b)==N and touch[a].sum()==0
        assert not np.intersect1d(np.union1d(a,b),np.r_[d.va,d.late]).size
        groups[seed]={'screened':a,'random':b}
        np.savez(A/f'indices_{seed}.npz',**groups[seed])
        raw=np.load(ROOT/f'splits_{seed}.npz')
        for name,ix in {**groups[seed],**{k:raw[k] for k in raw.files}}.items():
            counts.append(dict(seed=seed,group=name,n=len(ix),flagged=int(touch[ix].sum()),returns=int(back[ix].sum()),recordings=len(np.unique(r[ix]))))
    save('exposure',counts)
    for seed in SEEDS:
        for name,ix in groups[seed].items():
            tp.run(d,ix,seed,name,'scratch')
    print('Supplementary fits complete',flush=True)
def score():
    assert len(list(A.glob('*/complete.json')))==6
    d,r=setup()
    cal=json.loads((S/'angular/temporary_calibration.json').read_text())['late']['model']
    ref=ae.rays_for(d.y[d.late],cal)
    res=[];per=[]
    for seed in SEEDS:
        ix=np.load(A/f'indices_{seed}.npz')
        np.testing.assert_array_equal(r[ix['random']],r[ix['screened']])
        for name in ['random','screened']:
            folder=A/f'{name}_scratch_{seed}'
            history=[json.loads(x) for x in (folder/'history.jsonl').read_text().splitlines()]
            assert history[-1]['action']=='converged' and history[-1]['bad']==4 and sum(h['action']=='reduce' for h in history)==2
            gen=torch.Generator(device='cpu').manual_seed(seed)
            for h in history:
                order=ix[name][torch.randperm(N,generator=gen).numpy()]
                assert hashlib.sha256(order.tobytes()).hexdigest()[:16]==h['order']
            ck=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
            assert ck['epoch']==min(history,key=lambda x:x['val_deg'])['epoch']
            assert (ck['size'],ck['n'],ck['seed'],ck['arm'])==(name,N,seed,'scratch')
            net=model();net.load_state_dict(ck['state'],strict=True)
            assert abs(d.score(net)['val_deg']-ck['val_deg'])<1e-4
            p=d.predict(net,d.late)
            err=degrees(ae.rays_for(p,cal),ref)
            px=np.linalg.norm(p-d.y[d.late],axis=1)
            np.savez(folder/'predictions.npz',idx=d.late,xy=p,deg=err,px=px)
            res.append(dict(name=name,seed=seed,n=N,best_epoch=ck['epoch'],stop_epoch=len(history),val_deg=ck['val_deg'],late_deg=err.mean(),late_px=px.mean()))
            for i in range(32,41):
                mask=r[d.late]==i
                per.append(dict(name=name,seed=seed,record=i,n=int(mask.sum()),deg=err[mask].mean(),px=px[mask].mean()))
    save('results',res);save('by_record',per)
    print('All supplementary fits checked')
if __name__=='__main__':
    run()
    score()

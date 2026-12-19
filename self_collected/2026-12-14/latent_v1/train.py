"""Anneal synthetic to real inputs. Real-only validation, no assessment records available to the optimizer."""
import argparse,time
from common import *
from model import torch,Gaze,predict,track
BATCH=256
def dataset():
    x,r,t,y=capture();cs=cams(r,y)
    s=np.load(DATA/'synthetic.npz');p=np.load(DATA/'posterior.npz')
    em=read(DATA/'em.json');idx=p['idx']
    np.testing.assert_array_equal(idx,np.flatnonzero(np.isin(r,TRAIN)))
    np.testing.assert_array_equal(r[idx],p['record']);np.testing.assert_array_equal(t[idx],p['device_us'])
    assert np.all(p['weight'][np.max(p['post'][:,1:],axis=1)>.5]==0)
    assert set(TRAIN).isdisjoint(VAL+TEST) and set(VAL).isdisjoint(TEST)
    uid=s['uid'];seq=s['seq'];nr=len(idx);ns=len(uid);nu=len(s['kappa'])
    sub=sorted(set(p['subject'].tolist()));mapping={u:nu+1+j for j,u in enumerate(sub)}
    assert sub==[1] # archived validation recordings are all subject 1
    syn=dict(x=s['X'],cam=s['cameras'][seq],uid=uid+1,y=s['Y'],g=s['gaze'],
             w=(~(s['blink']|s['off'])).astype(float),blink=s['blink'],off=s['off'],prior=s['kappa'][uid])
    real=dict(x=x[idx],cam=cs[idx],uid=np.array([mapping[int(i)] for i in p['subject']]),y=p['center'],g=p['gaze'],
              w=p['weight'],blink=p['post'][:,2],off=p['post'][:,1],prior=np.array([em['bias_deg'][str(u)] for u in p['subject']]))
    values={}
    for k in syn:
        b=np.concatenate([syn[k],real[k]],axis=0)
        values[k]=torch.from_numpy(b.astype('u1' if k=='x' else 'i8' if k=='uid' else 'f',copy=False))
    va=np.flatnonzero(np.isin(r,VAL));assert len(va)==4977
    valid=(x[va],cs[va],np.full(len(va),mapping[1]),t[va],r[va],y[va])
    return values,ns,nr,valid,mapping
@torch.no_grad()
def val(net,va,device):
    x,c,u,t,r,y=va
    out=predict(net,x,c,u,device)
    gaze=track(t,r,out['gaze'],out['sd'],out['blink'],c)
    ref=optical(y.astype(float),c)
    return dict(val_deg=float(error(gaze,ref).mean()),val_optical=float(error(out['optical'],ref).mean()),
                val_px=float(np.linalg.norm(out['center']-y,axis=1).mean()),sd=float(out['sd'].mean()))
def main(args):
    torch.manual_seed(args.seed);torch.set_num_threads(6 if args.device=='cpu' else 2)
    rng=np.random.default_rng(args.seed)
    dest=P/args.name
    dest.mkdir(exist_ok=True)
    assert not (dest/'history.csv').exists(),'Use a fresh run directory.'
    d,ns,nr,va,mapping=dataset()
    device=args.device;net=Gaze(max(mapping.values())).to(device,memory_format=torch.channels_last)
    params=[v for k,v in net.named_parameters() if k!='kappa.weight']
    k0=net.kappa.weight.detach().clone()
    # EM supplies the initial offset. The embedding is further optimized by gradient descent.
    with torch.no_grad():
        for u,index in mapping.items():
            net.kappa.weight[index]=6*torch.atanh(d['prior'][ns:][d['uid'][ns:]==index][0].to(device)/6)
    opt=torch.optim.AdamW([{'params':params},{'params':[net.kappa.weight],'weight_decay':0.}])
    hist=[];best=np.inf
    schedule=[0.]*4+[.10,.25,.40,.55,.70,.80,.90,.95]+[1.]*8
    assert ns%4==0
    n=ns//4
    perm=rng.permutation(ns)
    used=np.zeros(ns,bool)
    def draw(m,cnt,base=0):
        if not cnt:return np.empty(0,dtype='i8')
        return np.concatenate([rng.permutation(m)+base for _ in range((cnt+m-1)//m)])[:cnt]
    dump(dest/'config.json',dict(seed=args.seed,device=device,schedule=schedule,batch=BATCH,subjects=mapping,
         train_real=TRAIN,validation=VAL,test=TEST,ns=ns,nr=nr,selection='min real validation causal error, pure real phase only',
         hashes={f.name:sha(f) for f in [DATA/'posterior.npz',DATA/'synthetic.npz',P/'model.py',P/'train.py']}))
    for e,frac in enumerate(schedule):
        start=time.monotonic();net.train()
        lr=.003 if e<9 else .0013 if e<15 else .00035
        for group in opt.param_groups:group['lr']=lr
        opt.param_groups[1]['lr']=lr*4
        count=nr if frac==1 else round(n*frac)
        sy=perm[e*n:(e+1)*n] if e<4 else draw(ns,0 if frac==1 else n-count)
        real=draw(nr,count,ns)
        used[sy]=True
        order=np.concatenate([sy,real]);rng.shuffle(order)
        if e>=3:assert used.all()
        assert int((order>=ns).sum())==count
        if frac==1:assert len(np.unique(order))==nr
        loss_sum=torch.zeros((),device=device)
        for i in range(0,len(order),BATCH):
            ix=torch.as_tensor(order[i:i+BATCH])
            a={k:v.index_select(0,ix).to(device,non_blocking=True) for k,v in d.items()}
            opt.zero_grad(set_to_none=True)
            out=net(a['x'],a['cam'],a['uid'])
            loss=net.objective(out,a['y'],a['g'],a['w'],a['blink'],a['off'],a['prior'])
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
            loss_sum+=loss.detach()*len(ix)
        metrics=val(net,va,device)
        kappa=6*torch.tanh(net.kappa.weight.detach()[mapping[1]]/6)
        row=dict(epoch=e+1,real_n=count,synthetic_n=len(sy),real_fraction=count/len(order),lr=lr,
            loss=float(loss_sum)/len(order),**metrics,kappa_yaw=float(kappa[0]),kappa_pitch=float(kappa[1]),seconds=round(time.monotonic()-start,2))
        assert np.isfinite(list(row.values())).all()
        hist.append(row);savecsv(dest/'history.csv',hist)
        print('epoch',e+1,'real',round(row['real_fraction'],3),'val',round(row['val_deg'],3),'opt',round(row['val_optical'],3),
              'px',round(row['val_px'],3),'sd',round(row['sd'],2),'sec',row['seconds'],flush=True)
        if (frac==1 and row['val_deg']<best) or e in (3,11,19):
            ck=dict(state=net.state_dict(),stats=row,subjects=mapping,count=max(mapping.values()))
            if e in (3,11,19):torch.save(ck,dest/f'epoch_{e+1}.pt')
            if frac==1 and row['val_deg']<best:
                torch.save(ck,dest/'best.pt');best=row['val_deg']
    assert torch.equal(net.kappa.weight[0],k0[0])
    dump(dest/'complete.json',dict(epochs=len(hist),best_validation_deg=best,total_synth=sum(q['synthetic_n'] for q in hist),
         total_real=sum(q['real_n'] for q in hist),actual_kappa_deg=(6*torch.tanh(net.kappa.weight.detach().cpu()/6)).numpy()))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    ap.add_argument('--name',default='run42');ap.add_argument('--seed',type=int,default=42)
    main(ap.parse_args())

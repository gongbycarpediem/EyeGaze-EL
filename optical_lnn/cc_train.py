"""Continuous optical CfC regression. All fitting tensors contain TRAIN users only."""
from goal_geometry import optics
from goal_train import Binocular,DualPool,links,z
from zero_data import HERE,TRAIN,VAL,OUT,save,digest,check,screen,torch,np,json,math
from cc_metric import DEST,unit
from zero_residual import features
from goal_predict import refine,smooth
from goal_drift import axis,sync
import time


def cuda(x):return torch.as_tensor(x,device='cuda')


def train_data():
    cached=dict(np.load(OUT/'raw.npz'))
    keep=cached['split']==0
    a={k:v[keep] for k,v in cached.items()}
    del cached
    assert np.unique(a['user']).tolist()==TRAIN and a['stable'].sum()==51001
    a['shift']=np.load(HERE/'one_degree/shifts.npy')[keep]
    a['patch']=np.load(OUT/'patch.npy',mmap_mode='r')[keep]
    geom=np.load(OUT/'features.npy')[keep]
    ms=json.loads((OUT/'calibration.json').read_text())['models']
    ms={k:m for k,m in ms.items() if int(k.split('_')[0]) in TRAIN}
    a['base']=features(a,ms,geom)
    return a


def val_data(fresh=False):
    file=DEST/'blind.npz'
    if not fresh and file.is_file():return dict(np.load(file))
    from goal_replay import stream
    chunks=[stream(u,j) for u in VAL for j in (0,1)]
    a={k:np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
    assert not a['xy'][~a['cal']].any()
    if not fresh:np.savez(file,**a)
    return a


def stacked(a):
    b=a['base']
    h=optics(a,a['shift'])
    return np.c_[h,np.arcsinh(5*(b[:,:3]-h[:,:3])),b[:,3:9]].astype('f4')


def pool(a,geom,window=7,cls=DualPool):
    p=cls.__new__(cls)
    k,_,live=z.windows(a)
    own=np.arange(len(k))
    start=np.maximum.accumulate(np.where(live[:,-2],0,own))
    offsets={3:[3,2,1,0],7:[7,4,2,0],11:[11,6,2,0]}[window]
    k=own[:,None]-offsets
    live=k>=start[:,None]
    k=np.maximum(k,start[:,None])
    t=a['ts'][k]
    gap=np.diff(t,prepend=t[:,:1],axis=1).astype('f4')/(40000.*window/3.)
    assert np.all(gap>=0)
    l,c=links(a)
    p.a=a
    p.clock=sync(a,c)
    p.k,p.dt,p.live,p.link=map(cuda,(k,gap,live,l))
    p.geom=cuda(geom)
    p.patch=cuda(a['patch'])
    if not a['split'].any():
        p.train=np.where(a['stable'])[0]
        p.tr=cuda(p.train)
        p.target=cuda(screen(a['xy'][p.train]).astype('f4'))
    else:
        assert not a['xy'][~a['cal']].any()
        p.val=np.where(a['split']==1)[0]
        p.cal=np.where(a['cal'])[0]
    return p


def meta(p):
    v,f=p.val,p.cal
    a=p.a
    return dict(user=a['user'][v],eye=a['eye'][v],ts=p.clock[v],index=a['index'][v],
          cal_user=a['user'][f],cal_xy=a['xy'][f],cal_ts=p.clock[f])


def correct(r,c,m):
    r=smooth(r,*(m[k] for k in ['user','eye','index','ts']))
    args=(r,c,m['cal_xy'],m['cal_user'],m['user'])
    return unit(refine(*args)+axis(*args,m['ts'],m['cal_ts'],.5,90.))


def predict(net,p):
    pred=lambda i:unit(z.predict(net,p,i)+z.predict(net,p,i,mirror=1))
    return dict(v=pred(p.val),c=pred(p.cal))


def fit(p,kind,seed,epochs=75,typ=Binocular,stepclass=z.Step,after=None):
    d=DEST/f'{kind}_{seed}';d.mkdir()
    assert np.unique(p.a['user']).tolist()==TRAIN and not p.a['split'].any()
    assert np.unique(p.a['user'][p.train]).tolist()==TRAIN
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed)
    net=typ(kind,p.geom.shape[1]).cuda()
    assert all(x.requires_grad for x in net.parameters())
    data=dict(initial=z.fingerprint(net),seed=seed,kind=kind,epochs=epochs,
      n=len(p.train),n_by_user=np.bincount(p.a['user'][p.train]).tolist(),train=TRAIN,
      frozen=0,parameters=sum(x.numel() for x in net.parameters()),
      scoring=digest(DEST/'protocol.json'),trainer=digest(__file__))
    save(d/'start.json',data)
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.005,fused=True)
    hist=[];start=time.perf_counter()
    step=stepclass(net,p)
    for ep in range(epochs):
        check()
        opt.param_groups[0]['lr']=.00002+.00058*(1+math.cos(math.pi*ep/(epochs-1)))/2
        if after:after(ep)
        order=torch.randperm(len(p.train),generator=gen)
        assert np.bincount(p.a['user'][p.train[order.numpy()]]).tolist()==data['n_by_user']
        loss,norm=step.epoch(opt,order)
        hist.append(loss)
    t=time.perf_counter()-start
    save(d/'trained.pt',net.state_dict())
    save(d/'run.json',dict(**data,history=hist,seconds=t,final=z.fingerprint(net),weight=digest(d/'trained.pt')))
    print(d.name,epochs,'epochs',round(t,1),'seconds',flush=True)
    return net,d


def validate(models,q):
    from cc_metric import score
    info=meta(q)
    if not (DEST/'cal_keys.npz').exists():np.savez_compressed(DEST/'cal_keys.npz',**info)
    preds=[]
    for net,d in models:
        rays=predict(net,q)
        np.savez_compressed(d/'rays.npz',**rays)
        preds.append(rays)
    v,c=[unit(np.mean([b[k] for b in preds],axis=0)) for k in ['v','c']]
    for x in (v,correct(v,c,info)):
        m=score(x,info)
        print('macro',m['macro'],'users',[round(r['mean'],3) for r in m['users'].values()],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    a=train_data()
    p=pool(a,stacked(a))
    models=[fit(p,'stack',i) for i in [7201,7202,7203]]
    a=val_data()
    validate(models,pool(a,stacked(a)))

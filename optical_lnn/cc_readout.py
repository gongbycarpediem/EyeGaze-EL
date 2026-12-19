"""Continuous angular readout. Fit with actual predictions on TRAIN imagery.

All input features are 3D continuous measurements. No coordinate list or
stimulus code at inference. A static-only loss may learn frequent directions!
"""
from cc_fuse import *
from zero_data import F
from cc_metric import score,loss,locked
from cc_noise import groups,noise
from cc_settle import settle

EPOCHS=55
SOURCES=('field','slip','speed')
ARMS='affine adapt field limb move relation slip speed stack support wide stretch'.split()

def measurements(seed=7201):
    a=train_data()
    k=np.flatnonzero(a['stable']|a['pursuit'])
    data=dict(user=a['user'][k],eye=a['eye'][k],index=a['index'][k],
              pos=a['xy'][k],static=a['stable'][k])
    for arm in SOURCES:
        p=pool(a,ellipse(a,'train')) if arm=='slip' else setup_new(a,'train',arm)
        typ=dict(field=Anchored,slip=Binocular,speed=AnchorSpeed)[arm]
        model=typ(arm,p.geom.shape[1]).cuda()
        path=DEST/f'{arm}_{seed}'/'trained.pt'
        model.load_state_dict(torch.load(path,weights_only=True))
        data[arm]=unit(z.predict(model,p,k)+z.predict(model,p,k,mirror=1)).astype('f4')
        print(arm,len(k),flush=True)
    np.savez_compressed(DEST/f'train_preds{seed}.npz',**data)

class Mapper(torch.nn.Module):
    def __init__(self,limit=1.85):
        super().__init__()
        nn=torch.nn
        self.register_buffer('freq',torch.randn(3,256)*torch.logspace(.3,limit,256))
        self.body=nn.Sequential(nn.Linear(512,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,3))

    def forward(self,x):
        f=x@self.freq
        delta=self.body(torch.cat([f.cos(),f.sin()],-1)).tanh()
        return F.normalize(x+.08*delta,dim=-1)

def fitmap(seed,kind='mixed',source=7201):
    d=DEST/f'{kind}_{seed}'
    d.mkdir()
    tr=np.load(DEST/f'train_preds{source}.npz')
    assert np.unique(tr['user']).tolist()==TRAIN
    i=tr['static'].copy()
    if kind=='omit':
        # Falsification control. Drop random locations only from readout fitting.
        pos,inv=np.unique(tr['pos'][i],axis=0,return_inverse=True)
        keep=np.random.default_rng(817).permutation(len(pos))>=len(pos)//4
        i[i]=keep[inv.reshape(-1)]
    if kind=='mixed':i[:]=True
    xy=tr['pos'][i]
    target=cuda(screen(xy).astype('f4'))
    inputs=cuda(np.stack([tr[key][i] for key in SOURCES]))
    n=len(target)
    static=cuda(tr['static'][i])
    torch.manual_seed(seed)
    net=Mapper(1.05 if kind=='slow' else 1.85).cuda()
    init=z.fingerprint(net)
    data=dict(initial=init,seed=seed,kind=kind,source_seed=source,source=digest(DEST/f'train_preds{source}.npz'),
              sources=list(SOURCES),epochs=EPOCHS,n=n,n_by_user=np.bincount(tr['user'][i]).tolist(),
              train=TRAIN,frozen=0,scoring=digest(DEST/'protocol.json'),trainer=digest(__file__))
    save(d/'start.json',data)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,fused=True)
    hist=[]
    start=time.perf_counter()
    for ep in range(EPOCHS):
        check()
        opt.param_groups[0]['lr']=.00008+.00192*(1+math.cos(math.pi*ep/(EPOCHS-1)))*.5
        total=torch.zeros((),device='cuda')
        for j in torch.randperm(n,device='cuda').split(1024):
            # Mix the three measured predictors without consulting target coordinates.
            mix=torch.rand((len(inputs),len(j),1),device='cuda')**2
            x=F.normalize((mix*inputs[:,j,:]).sum(0),dim=1)
            if kind!='clean':
                x=F.normalize(x+torch.randn_like(x)*np.deg2rad(.8),dim=1)
            err=z.objective(net(x),target[j])
            wt=torch.where(static[j],1.,.5)
            objective=(wt*err).sum()/wt.sum()
            opt.zero_grad(set_to_none=True)
            objective.backward()
            opt.step()
            total+=objective.detach()*len(j)
        hist.append(float(total.item()/n))
    save(d/'trained.pt',net.state_dict())
    save(d/'run.json',dict(**data,history=hist,seconds=time.perf_counter()-start,
         final=z.fingerprint(net),weight=digest(d/'trained.pt')))
    print('fit',kind,seed,n,flush=True)

def inference(x,kind,seed):
    net=Mapper().cuda()
    net.load_state_dict(torch.load(DEST/f'{kind}_{seed}'/'trained.pt',weights_only=True))
    with torch.no_grad():
        return unit(torch.cat([net(s) for s in cuda(x.astype('f4')).split(1024)]).cpu().numpy())

def corrected(v,c,m):
    return noise(settle(v,m,.35,1.5),c,m)

def result(kinds,seed):
    arms=[k for k in ARMS if (DEST/f'{k}_7203'/'rays.npz').exists()]
    m=dict(np.load(DEST/'cal_keys.npz'),**np.load(DEST/'shift_keys.npz'))
    x=corrected(*groups(arms),m)
    for k in ['before']+list(kinds):
        y=x if k=='before' else inference(x,k,seed)
        s=score(y,m)
        print(k,seed,round(s['macro'],6),[round(r['mean'],3) for r in s['users'].values()],flush=True)

if __name__=='__main__':
    import sys
    torch.set_num_threads(2)
    if not (DEST/'train_preds7201.npz').exists():measurements()
    kinds=sys.argv[1:] or ['clean','jitter','mixed','slow','omit']
    for k in kinds:fitmap(8101,k)
    result(kinds,8101)

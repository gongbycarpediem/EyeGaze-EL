"""Causal binocular screen supervision. No input from older checkpoints."""
from zero_data import *
import zero_train as z
from zero_residual import features
from torch import nn
import time,argparse

G=HERE/'one_degree'
SEEDS=[6601,6602,6603]


def links(a):
    t=a['ts']
    own=np.arange(len(t))
    link=own.copy()
    log={}
    for u in np.unique(a['user']):
        same=a['user']==u
        cal=np.flatnonzero(same&a['cal'])
        # The only screen coordinates referenced in this function.
        cx=a['xy'][cal]
        diffs=[]
        for coord in np.unique(cx,axis=0):
            group=cal[(cx==coord).all(1)]
            l,r=[t[group[a['eye'][group]==j]] for j in (0,1)]
            if len(l)*len(r):diffs.append(np.median(r)-np.median(l))
        assert len(diffs)>=7
        offset=int(np.median(diffs))
        safety=max(40000,int(np.max(abs(np.array(diffs)-offset))))
        # Skip the most recent 40+ ms to cover clock-offset uncertainty.
        for j in (0,1):
            for g in np.unique(a['split'][same]):
                ix=np.flatnonzero(same&(a['split']==g)&(a['eye']==j))
                other=np.flatnonzero(same&(a['split']==g)&(a['eye']!=j))
                aligned=t[ix]+(1-2*j)*offset
                at=np.searchsorted(t[other],aligned-safety,side='right')-1
                valid=(at>=0)&(aligned-t[other[at]]<=150000)
                link[ix[valid]]=other[at[valid]]
                assert np.all(aligned[valid]-t[link[ix[valid]]]>=safety)
        log[str(u)]=dict(offset_us=offset,guard_us=safety,paired=int((link[same]!=own[same]).sum()))
    assert np.all(a['split']==a['split'][link]) and np.all(a['user']==a['user'][link])
    return link,log


class DualPool(z.Pool):
    def args(self,ids,fx):
        keys=self.k[ids]
        ix=torch.stack([keys,self.link[keys]],dim=2)
        return self.patch[ix],self.geom[ix],self.dt[ids],self.live[ids],fx


def setup():
    p=DualPool()
    a=p.a
    m=json.loads((OUT/'calibration.json').read_text())['models']
    p.geom=torch.as_tensor(features(a,m,p.geom.cpu().numpy()),device='cuda')
    link,log=links(a)
    assert np.all(a['split'][link[p.used]]==0)
    p.link=torch.as_tensor(link,device='cuda')
    save(G/'clock.json',log)
    return p


class Binocular(nn.Module):
    def __init__(self,arm,n=17):
        super().__init__()
        self.arm=arm
        self.tile=nn.Linear(16,8)
        self.embed=nn.Linear(512,24)
        self.f=nn.Sequential(nn.Linear(24+n+3,64),nn.SiLU(),nn.Linear(64,48))
        self.mix=nn.Sequential(nn.Linear(96+64+1,64),nn.Tanh(),nn.Linear(64,5*64))
        self.head=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,11))
        self.register_buffer('parity',torch.tensor([-1.,1,1,-1,1,1,-1,1,1,1,1,-1,1,1,1,1,1]+
                            [-1.,1,1]*((n-17)//3)))
        self.register_buffer('decay',torch.linspace(-.8,2.2,64))
        self.register_buffer('pref',torch.tensor([-3.,-2.,-1.5,1.0]).repeat_interleave(2))

    def forward(self,patch,geom,dt,active,fx):
        b,t,eyes=patch.shape[:3]
        mirror=fx[:,0]>0
        flip=torch.where(mirror[:,None],self.parity,1.)
        geo=geom*flip[:,None,None,:]
        im=torch.where(mirror[:,None,None,None,None],patch.flip(-1),patch).float()
        im=(im/(im.mean((-1,-2),keepdim=True)+4)).clamp(0,2.5)-.9
        v=im.reshape(b,t,eyes,8,4,8,4).transpose(4,5).reshape(b,t,eyes,64,16)
        w=self.embed(F.silu(self.tile(v)).flatten(3)).tanh()*(fx[:,1:2,None,None]==0)
        r=geo[:,:,:,:3]
        shape=torch.cat([w,geo,((r-r.flip(2))*4).asinh()],-1)
        val=self.f(shape).flatten(2)
        gap=dt.unsqueeze(-1)
        h=val.new_zeros((b,64))
        for i in range(t):
            a,c,d,e,f=self.mix(torch.cat([val[:,i],h,gap[:,i]],1)).chunk(5,-1)
            candidate=torch.lerp(a.tanh(),c.tanh(),(d+e*gap[:,i]).sigmoid())
            keep=torch.where(gap[:,i]>0,(-gap[:,i]*F.softplus(f+self.decay)).exp(),0.)
            h=torch.where(active[:,i,None],torch.lerp(candidate,h,keep),h)
        out=self.head(h)
        vote=(out[:,3:]+self.pref).masked_fill(~active.repeat_interleave(2,dim=1),-1000).softmax(-1)
        p=(r.flatten(1,2)*vote[:,:,None]).sum(1)+.5*out[:,:3].tanh()
        return F.normalize(p*flip[:,:3],dim=-1)


def fit(p,arm,seed,model=Binocular,epochs=100):
    d=G/f'{arm}_{seed}'
    d.mkdir(exist_ok=False)
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed)
    net=model(arm,p.geom.shape[1]).cuda()
    assert all(x.requires_grad for x in net.parameters())
    meta=dict(arm=arm,seed=seed,initial=z.fingerprint(net),n_param=sum(x.numel() for x in net.parameters()),
        files={k:digest(HERE/k) for k in ['goal_train.py','zero_data.py','zero_residual.py','zero_cal.py','zero_train.py']},
        train_targets=len(p.train),by_user=p.count.tolist(),epoch=epochs,steps=epochs*math.ceil(len(p.train)/z.BATCH),
        training_users=TRAIN,validation_users=VAL,loss='screen angular radians',frozen=0)
    clock=time.perf_counter()
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.003,fused=True)
    step=z.Step(net,p)
    hist=[]
    for ep in range(epochs):
        check()
        opt.param_groups[0]['lr']=3e-5+.00057*(1+math.cos(math.pi*ep/(epochs-1)))/2
        order=torch.randperm(len(p.train),generator=gen)
        assert np.array_equal(np.bincount(p.a['user'][p.train[order.numpy()]]),p.count)
        loss,_=step.epoch(opt,order)
        hist.append(loss)
    meta.update(history=hist,seconds=time.perf_counter()-clock,final=z.fingerprint(net))
    save(d/'final.pt',dict(state=net.state_dict(),arm=arm,seed=seed,epoch=epochs))
    # Fix mirror averaging for every new model. No epoch selection.
    y=lambda ids:unit(.5*(z.predict(net,p,ids)+z.predict(net,p,ids,mirror=1)))
    v=y(p.val)
    cal=np.flatnonzero(p.a['split']==2)
    np.savez_compressed(d/'pred.npz',val=v,cal=y(cal))
    meta.update(train=z.score(y(p.train),p,p.train,TRAIN),val=z.score(v,p,p.val,VAL))
    save(d/'run.json',meta)
    print(arm,seed,meta['train']['macro'],meta['val'],meta['seconds'],flush=True)


if __name__=='__main__':
    G.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    p=setup()
    for seed in SEEDS:fit(p,'dual',seed)

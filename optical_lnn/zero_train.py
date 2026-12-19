"""From-scratch supervised EBV screen gaze. Only imports the fresh raw loader."""
from zero_data import OUT,TRAIN,VAL,screen,angle,check,save,digest,HERE
import argparse,json,time,math,hashlib,msvcrt
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SEEDS=(6501,6502,6503)
ARMS=('sphere','pair')
BATCH=512
EPOCHS=120


def windows(a):
    n=len(a['index'])
    dt=np.diff(a['ts'])
    cont=(np.diff(a['index'])==1)&(dt>0)&(dt<=100000)
    for k in ['user','eye','split']:cont &= np.diff(a[k])==0
    first=np.maximum.accumulate(np.where(np.r_[True,~cont],np.arange(n),0))
    k=np.arange(n)[:,None]-np.arange(3,-1,-1)
    live=k>=first[:,None]
    k=np.maximum(first[:,None],k)
    gap=np.diff(a['ts'][k],axis=1,prepend=a['ts'][k[:,:1]]).astype(np.float32)/40000
    for x in ['user','eye','split']:assert np.all(a[x][k]==a[x][:,None])
    assert np.all(a['index'][k]<=a['index'][:,None])
    assert np.all((gap>=0)&(gap<=2.5))
    return k,gap,live


class Pool:
    def __init__(self):
        raw=json.loads((OUT/'raw.json').read_text())
        cal=json.loads((OUT/'calibration.json').read_text())
        assert digest(OUT/'raw.npz')==raw['data']==cal['raw']
        assert digest(OUT/'features.npy')==cal['features'] and digest(OUT/'patch.npy')==raw['patch']
        assert digest(HERE/'zero_data.py')==raw['code'] and digest(HERE/'zero_cal.py')==cal['code']
        self.hashes=dict(raw=raw['data'],features=cal['features'],patch=raw['patch'],
                         raw_code=raw['code'],cal_code=cal['code'])
        self.a=a=dict(np.load(OUT/'raw.npz'))
        self.geom=torch.as_tensor(np.load(OUT/'features.npy'),device='cuda')
        self.patch=torch.as_tensor(np.load(OUT/'patch.npy'),device='cuda')
        self.all_train=np.flatnonzero(a['split']==0)
        self.train=np.flatnonzero((a['split']==0)&a['stable'])
        self.val=np.flatnonzero(a['split']==1)
        self.tr=torch.as_tensor(self.train,device='cuda')
        self.count=np.bincount(a['user'][self.train])
        assert len(self.train)==51001 and len(self.val)==41969 and len(self.all_train)==261663
        assert np.unique(a['user'][self.train]).tolist()==TRAIN and np.unique(a['user'][self.val]).tolist()==VAL
        assert a['stable'][self.val].sum()==8011 and not a['cal'][self.val].any()
        # Only screen positions of training endpoints exist in the loss tensor.
        self.target=torch.as_tensor(screen(a['xy'][self.train]),dtype=torch.float,device='cuda')
        k,dt,live=windows(a)
        self.k,self.dt,self.live=[torch.as_tensor(v,device='cuda') for v in (k,dt,live)]
        self.used=np.unique(k[self.train])
        assert np.all(a['split'][self.used]==0)

    def args(self,ids,fx):
        ix=self.k[ids]
        return self.patch[ix],self.geom[ix],self.dt[ids],self.live[ids],fx


class ScreenNet(nn.Module):
    """Shared 4x4, stride-4 convolution, spatial readout and a causal CfC."""
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.local=nn.Linear(16,6)
        self.embed=nn.Linear(64*6,16)
        self.project=nn.Linear(17+3+16+1,48)
        self.mix=nn.Sequential(nn.Linear(96,48),nn.Tanh(),nn.Linear(48,5*48))
        self.head=nn.Sequential(nn.Linear(48,48),nn.SiLU(),nn.Linear(48,7))
        self.register_buffer('parity',torch.tensor([-1.,1,1,-1,1,1,-1,1,1,1,1,-1,1,1,1,1,1]))
        self.register_buffer('pref',torch.tensor([-3.,-2.,-1.5,1.0]))
        self.register_buffer('decay',torch.linspace(-.8,2.2,48))
        mask=torch.ones(17)
        if arm.startswith('sphere'):mask[3:6]=0.
        self.register_buffer('mask',mask)

    def forward(self,patch,geom,dt,active,fx):
        b,t=patch.shape[:2]
        if self.arm.endswith('_repeat'):
            patch=patch[:,-1:].expand_as(patch)
            geom=geom[:,-1:].expand_as(geom)
        mirror=fx[:,0]>0
        flip=torch.where(mirror[:,None],self.parity,1.)
        geo=geom*flip[:,None,:]*self.mask
        im=torch.where(mirror[:,None,None,None],patch.flip(-1),patch).float()
        im=(im/(im.mean((-1,-2),keepdim=True)+4)).clamp(0,2.5)-.9
        tiles=im.reshape(b,t,8,4,8,4).transpose(3,4).reshape(b,t,64,16)
        z=self.embed(F.silu(self.local(tiles)).flatten(2)).tanh()
        # Per-window image-branch dropout; deterministic at inference.
        z=z*(fx[:,1:2,None]==0)
        delta=torch.diff(geo[:,:,:3],prepend=geo[:,:1,:3],dim=1)
        gap=dt.unsqueeze(-1)
        drive=F.silu(self.project(torch.cat([geo,(delta*8).asinh(),z,gap],-1)))
        h=torch.zeros_like(drive[:,0])
        for i in range(t):
            f=self.mix(torch.cat([drive[:,i],h],-1))
            p,q,s,k,rate=f.chunk(5,-1)
            goal=torch.lerp(p.tanh(),q.tanh(),(s*gap[:,i]+k).sigmoid())
            keep=torch.where(gap[:,i]>0,(-gap[:,i]*F.softplus(rate+self.decay)).exp(),0.)
            h=torch.where(active[:,i,None],torch.lerp(goal,h,keep),h)
        v=self.head(h)
        attn=(v[:,3:]+self.pref).masked_fill(~active,-1000).softmax(-1)
        direction=(geo[:,:,:3]*attn[:,:,None]).sum(1)+.5*v[:,:3].tanh()
        return F.normalize(direction*flip[:,:3],dim=-1)


def objective(p,y):
    return torch.atan2((torch.linalg.cross(p,y).square().sum(-1)+1.e-8).sqrt(),(p*y).sum(-1))


def fingerprint(model):
    code=hashlib.sha256()
    for p in model.parameters():code.update(p.detach().cpu().numpy().tobytes())
    return code.hexdigest()


class Step:
    def __init__(self,model,pool):
        self.idx=torch.arange(BATCH,device='cuda')
        self.fx=torch.zeros(BATCH,2,device='cuda')
        self.valid=torch.ones(BATCH,device='cuda')
        def run():
            pred=model(*pool.args(pool.tr[self.idx],self.fx))
            err=objective(pred,pool.target[self.idx])
            loss=(err*self.valid).sum()/self.valid.sum()
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
            return loss.detach(),norm
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                model.zero_grad(set_to_none=True)
                loss,_=run()
        torch.cuda.current_stream().wait_stream(stream)
        grad=[p.grad.clone() for p in model.parameters()]
        assert all(g.isfinite().all() and g.abs().max()>0. for g in grad)
        model.zero_grad(set_to_none=True)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self.loss,self.norm=run()
        for _ in range(2):
            self.graph.replay()
            torch.testing.assert_close(self.loss,loss)
            for g,p in zip(grad,model.parameters()):
                torch.testing.assert_close(g,p.grad,rtol=1.e-4,atol=1.e-6)

    def epoch(self,opt,order):
        self.valid.fill_(1)
        total=torch.zeros((),device='cuda')
        norm=total.clone()
        effects=(torch.rand(len(order),2,device='cuda')<torch.tensor([.5,.25],device='cuda')).float()
        for ix,fx in zip(order.cuda().split(BATCH),effects.split(BATCH)):
            self.idx[:len(ix)].copy_(ix)
            self.fx[:len(ix)].copy_(fx)
            if len(ix)!=BATCH:self.valid[len(ix):]=0.
            self.graph.replay()
            total.add_(self.loss,alpha=len(ix))
            norm=torch.maximum(norm,self.norm)
            opt.step()
        assert torch.isfinite(norm) and torch.isfinite(total)
        return total.item()/len(order),norm.item()


@torch.no_grad()
def predict(model,pool,idx,mirror=0):
    model.eval()
    pred=[]
    for ids in torch.as_tensor(idx,device='cuda').split(BATCH):
        fx=torch.zeros((len(ids),2),device='cuda')
        fx[:,0]=mirror
        pred.append(model(*pool.args(ids,fx)))
    return torch.cat(pred).cpu().numpy()


def score(yhat,pool,ids,users):
    ok=pool.a['stable'][ids]
    u=pool.a['user'][ids][ok]
    e=angle(yhat[ok],screen(pool.a['xy'][ids][ok]))
    raw=[float(e[u==k].mean()) for k in users]
    return dict(macro=float(np.mean(raw)),per=raw,pooled=float(e.mean()),n=len(e))


def train(pool,arm,seed):
    path=OUT/f'{arm}_{seed}'
    path.mkdir(exist_ok=True)
    check()
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed)
    net=ScreenNet(arm).cuda()
    start_id=fingerprint(net)
    init={k:p.detach().cpu().clone() for k,p in net.named_parameters()}
    proto=dict(arm=arm,seed=seed,initial_sha256=start_id,initial='all learned weights random',
         train=TRAIN,val=VAL,train_targets=len(pool.train),val_targets=8011,
         seen_as_inputs=len(pool.used),calibration='fresh raw CAL only',
         parameters=sum(p.numel() for p in net.parameters()),
         frozen=sum(p.numel() for p in net.parameters() if not p.requires_grad),
         epochs=EPOCHS,selection='none, last epoch',test_opened=False,
         hashes=pool.hashes,code=digest(__file__),batch=BATCH,
         torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
    if (path/'protocol.json').exists():
        assert json.loads((path/'protocol.json').read_text())==proto
        if (path/'complete.json').exists():return
    assert not proto['frozen']
    save(path/'protocol.json',proto)
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.001,fused=True)
    step=Step(net,pool)
    history=[]
    for ep in range(1,EPOCHS+1):
        check()
        tick=time.perf_counter()
        lr=3e-5+.00057*(1+math.cos(math.pi*(ep-1)/(EPOCHS-1)))/2
        opt.param_groups[0]['lr']=lr
        order=torch.randperm(len(pool.train),generator=gen)
        assert np.array_equal(np.bincount(pool.a['user'][pool.train[order.numpy()]]),pool.count)
        loss,norm=step.epoch(opt,order)
        history.append(dict(epoch=ep,lr=lr,loss_rad=loss,max_norm=norm,n=len(order),
                            by_user=pool.count.tolist(),seconds=time.perf_counter()-tick))
        if ep%10==0:save(path/'history.json',history)
    change={k:float((p.detach().cpu()-init[k]).abs().max()) for k,p in net.named_parameters()}
    assert min(change.values())>0.
    save(path/'final.pt',dict(state=net.state_dict(),arm=arm,epoch=EPOCHS,seed=seed))
    # No validation queries made until the final weight file exists.
    v=predict(net,pool,pool.val)
    np.save(path/'val.npy',v)
    report=dict(val=score(v,pool,pool.val,VAL),train=score(predict(net,pool,pool.train),pool,pool.train,TRAIN),
        test_opened=False,initial_sha256=start_id,final_sha256=fingerprint(net),
        file=digest(path/'final.pt'),max_change_by_tensor=change)
    save(path/'complete.json',report)
    print(path.name,report['train']['macro'],report['val'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',default=ARMS)
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    opts=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    with (OUT/'train.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        pool=Pool()
        for seed in opts.seeds:
            for arm in opts.arms:train(pool,arm,seed)

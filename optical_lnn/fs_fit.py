"""One epoch is an exact permutation of all labelled training frames."""
import sys,time,json,hashlib
from fs_source import labels,token,counts,sha,RUN
from cc_spectrum import Spectrum
from cc_relative import relative,AnchorPool,build_anchors
from cc_train import TRAIN,HERE,DEST,pool,cuda,torch,screen,np,save,z,math,check

class SPool(AnchorPool):
    def args(self,ids,fx):
        result=super().args(ids,fx)
        if not hasattr(self,'ev'):return result
        ids=torch.cat([ids,self.support])
        v=torch.stack([ids,self.link[ids]],dim=1)
        return (*result,self.ev[v])

def train_only(kind):
    a=labels('train')
    lock=json.loads((RUN/'population.json').read_text())['train']
    assert token(a)==lock['sha'] and counts(a)==lock['counts']
    a['split']=np.zeros(len(a['user']),int)
    if kind=='SNN':
        from fs_spike import snn_pool
        p=snn_pool(a)
    else:
        a['patch']=np.load(DEST/'train_wide.npy')
        h=np.load(DEST/'train_ell.npy')
        assert len(h)==len(a['user'])==len(a['patch'])
        p=build_anchors(pool(a,relative(a,h),cls=SPool))
    if kind!='LNN':
        from fs_spike import event_tensor
        p.ev=event_tensor(a)
    p.train=np.flatnonzero(a['label'])
    p.tr=cuda(p.train)
    p.target=cuda(screen(a['xy'][p.train]).astype('f4'))
    assert np.unique(a['user'][p.train]).tolist()==TRAIN
    return p

def network(kind,p):
    if kind=='LNN':return Spectrum(kind,p.geom.shape[1])
    from fs_spike import Spiking,Joint
    if kind=='SNN':return Spiking()
    return Joint(kind,p.geom.shape[1])

def run(kind,p,seed,epochs):
    d=RUN/f'{kind}_{seed}';d.mkdir()
    torch.manual_seed(seed)
    net=network(kind,p).cuda()
    assert all(k.requires_grad for k in net.parameters())
    train=p.a['user'][p.train]
    n=len(train)
    per=np.bincount(train)
    assert np.flatnonzero(per).tolist()==TRAIN and n==244972
    initial=z.fingerprint(net)
    manifest=dict(kind=kind,seed=seed,initial=initial,n=n,epochs=epochs,parameters=sum(w.numel() for w in net.parameters()),
            train=TRAIN,train_counts=per.tolist(),trainer=sha(__file__),
            population=sha(RUN/'population.json'),target='original EBV frame filename, column and row',frozen=0)
    if kind!='LNN':manifest['spiking']=sha(HERE/'fs_spike.py')
    save(d/'start.json',manifest)
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.005,fused=True)
    gen=torch.Generator().manual_seed(seed)
    step=z.Step(net,p)
    clock=time.perf_counter()
    with (d/'epochs.jsonl').open('x') as log:
        for ep in range(epochs):
            check()
            opt.param_groups[0]['lr']=.000025+.000775*(1+math.cos(math.pi*ep/(epochs-1)))/2
            order=torch.randperm(n,generator=gen)
            perm=order.numpy()
            assert np.all(np.bincount(perm,minlength=n)==1)
            num=np.bincount(train[perm])
            assert (num==per).all()
            loss,norm=step.epoch(opt,order)
            r=dict(epoch=ep+1,users={int(i):int(num[i])for i in TRAIN},steps=math.ceil(n/z.BATCH),
                   distinct_frames=n,loss_rad=loss,order=hashlib.sha256(perm.tobytes()).hexdigest())
            log.write(json.dumps(r)+'\n');log.flush()
            if ep%8==0:print(d.name,ep+1,n,loss,flush=True)
    save(d/'net.pt',net.state_dict())
    save(d/'done.json',dict(**manifest,final=z.fingerprint(net),weights=sha(d/'net.pt'),epochs_sha=sha(d/'epochs.jsonl'),seconds=time.perf_counter()-clock))
    print(d.name,'complete',flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    kind=sys.argv[1]
    assert kind in ('SNN','LNN','Fusion')
    p=train_only(kind)
    for seed in map(int,sys.argv[2:]):run(kind,p,seed,32)

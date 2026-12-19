"""Retrain optical liquid heads against settled screen targets, TRAIN-only."""
from dataclasses import asdict
from pathlib import Path
import argparse, json, math, msvcrt, time
import numpy as np
import torch
from optical_data import SOURCE, TRAIN, VAL, digest
from fit_optical import HERE, save
from fusion_lnn import setup, joined, Fusion, fusion_spec, RefStep, policy, window_check, SEEDS
from score_support import support

OUT=HERE/'screen_runs'
ARMS=('join','join_raw_two')
EPOCHS=24


def load_screen(poll):
    gpu,store,base=setup(poll)
    d=gpu.d
    gpu.patch=joined(store)
    window_check(gpu,4)
    meta=support(d)
    with np.load(SOURCE/'data/targets.npz') as z:
        screen=torch.from_numpy(z['nominal'].copy())
    ok=screen.isfinite().all(1)
    assert torch.all(~ok|d.y['reference'].isfinite().all(1))
    assert [int(ok[i].sum()) for i in (d.tr,d.va)]==[47466,7585]
    assert (screen[ok].norm(dim=-1)-1.).abs().max()<1.e-5
    for row in meta['streams']:
        sel=(d.y['user']==row['user'])&(d.y['eye']==row['eye'])
        assert int((sel&ok).sum())==row['settled']>0
    gpu.labels={k:gpu.labels[k] for k in d.f500.CAL_KEYS}
    gpu.valid=ok[d.tr].cuda()
    gpu.known=ok
    gpu.screen=screen
    gpu.vi=d.va[ok[d.va]]
    gpu.vcal={k:d.y[k][gpu.vi].cuda() for k in d.f500.CAL_KEYS}
    gpu.vtarget=screen[gpu.vi].cuda()
    gpu.vuser=d.y['user'][gpu.vi].cuda()
    gpu.vmask=torch.stack([gpu.vuser==u for u in VAL])
    gpu.trvalid=torch.where(ok[d.tr])[0]
    return gpu,base,meta


def angular(ray,target):
    # Radians, smoothed atan2 in the vicinity of zero. No pupil-position term.
    cross2=torch.linalg.cross(ray,target).square().sum(-1)
    return torch.atan2((cross2+1.e-8).sqrt(),(ray*target).sum(-1))


def bind_loss(gpu,mode):
    d=gpu.d
    assert mode in ('screen','control')
    target=(gpu.screen if mode=='screen' else d.y['reference'])[d.tr].cuda()
    target=torch.where(gpu.valid[:,None],target,target.new_tensor([0.,0.,1.]))
    def loss(out,rank,keep):
        if out.shape[-1]==2:
            out=d.f500.mixed_ray(out,{k:v[rank] for k,v in gpu.labels.items()})
        err=angular(out,target[rank])
        use=gpu.valid[rank]&keep
        return 8*(err*use).sum()/use.sum().clamp_min(1)
    gpu.loss=loss


@torch.no_grad()
def predict(gpu,model,ids):
    model.eval()
    return torch.cat([model(*gpu.inputs(i,model.spec)) for i in ids.cuda().split(512)])


@torch.no_grad()
def evaluate(gpu,model):
    p=predict(gpu,model,gpu.vi)
    ray=gpu.d.f500.mixed_ray(p,gpu.vcal) if p.size(-1)==2 else p
    e=gpu.d.f500.angle(ray,gpu.vtarget)
    per=(e*gpu.vmask).sum(1)/gpu.vmask.sum(1)
    assert torch.isfinite(per).all()
    return per.cpu().tolist()


def fit(gpu,arm,spec,cls,seed,mode,poll,extra=None):
    name=f'{mode}_{arm}_{seed}'
    dest=OUT/name
    dest.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed)
    bind_loss(gpu,mode)
    model=cls(spec).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1.e-4,fused=True)
    proto=dict(arm=arm,mode=mode,spec=asdict(spec),seed=seed,train=TRAIN,val=VAL,
        epochs=EPOCHS,train_frames=len(gpu.train),train_targets=len(gpu.trvalid),
        val_frames=len(gpu.d.va),val_targets=len(gpu.vi),test_opened=False,
        parameters=sum(p.numel() for p in model.parameters()),batch=512,
        objective='8*smoothed angular radians; no xy term',
        target='nominal' if mode=='screen' else 'automatic, same settled endpoints',
        lr='2e-4 epochs 1-10 then cosine to 2e-5',selection='val macro screen angle',
        initial='fresh random head; frozen VisionSSM',driver=digest(__file__),extra=extra,
        torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
    if (dest/'protocol.json').exists():
        assert json.loads((dest/'protocol.json').read_text())==proto
        if (dest/'complete.json').exists():return
    save(dest/'protocol.json',proto)
    step=RefStep(model,gpu)
    best=1e9
    history=[]
    for epoch in range(1,EPOCHS+1):
        poll()
        lr=2e-5+1.8e-4*.5*(1+math.cos(math.pi*max(0,epoch-10)/(EPOCHS-10)))
        opt.param_groups[0]['lr']=lr
        order=torch.randperm(len(gpu.train),generator=gen)
        user=gpu.d.y['user'][gpu.d.tr[order]]
        counts=torch.bincount(user)
        assert torch.equal(counts,gpu.d.counts)
        assert gpu.known[gpu.d.tr[order]].sum()==47466
        model.train()
        start=time.perf_counter()
        loss,norm=step.epoch(opt,order,poll)
        val=evaluate(gpu,model)
        score=float(np.mean(val))
        history.append(dict(epoch=epoch,lr=lr,seen=len(order),labeled=47466,updates=512,
            by_user={str(u):int(counts[u]) for u in TRAIN},mean_batch_loss=loss,
            max_grad_norm=norm,per_user=val,score=score,seconds=time.perf_counter()-start))
        w=dict(model=model.state_dict(),seed=seed,epoch=epoch,spec=asdict(spec),arm=arm,
               mode=mode,mean=gpu.d.mean,scale=gpu.d.scale)
        if epoch==10:save(dest/'epoch10.pt',w)
        if score<best:
            best=score
            save(dest/'best.pt',w)
        save(dest/'history.json',history)
    assert not gpu.effects[gpu.d.va.cuda()].any()
    gpu.effects.zero_()
    ps={}
    for tag in ('best','epoch10'):
        ck=torch.load(dest/(tag+'.pt'),map_location='cpu',weights_only=True)
        model.load_state_dict(ck['model'])
        assert abs(float(np.mean(evaluate(gpu,model)))-history[ck['epoch']-1]['score'])<1.e-5
        ps[tag]=predict(gpu,model,gpu.d.va).cpu().numpy()
    np.savez_compressed(dest/'predictions.npz',**ps)
    result=dict(best=min(history,key=lambda x:x['score']),epoch10=history[9],test_opened=False)
    save(dest/'complete.json',result)
    print(name,'best',best,'ep10',history[9]['score'],flush=True)


def poller():
    policy.DEST=OUT
    last=0.
    def poll():
        nonlocal last
        if time.monotonic()-last>1.:
            policy.check_pause()
            last=time.monotonic()
    poll()
    return poll


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--modes',nargs='+',default=['screen','control'])
    parser.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with (OUT/'fit.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        poll=poller()
        gpu,base,meta=load_screen(poll)
        save(OUT/'support.json',meta)
        for mode in args.modes:
            for seed in args.seeds:
                for arm in ARMS:
                    fit(gpu,arm,fusion_spec(arm,base),Fusion,seed,mode,poll)

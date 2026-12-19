"""Longer fixed-budget replication. No evaluation until epoch 72 is saved."""
from dataclasses import asdict
import json, math, time, msvcrt
import numpy as np
import torch
import screen_train as t
from screen_ray import prepare, RaySpec, LiquidRay

SEEDS=(5501,5502,5503)
EPOCHS=72


def fit(gpu,arm,seed,poll):
    folder=t.OUT/f'fixed_{arm}_{seed}'
    folder.mkdir(exist_ok=True)
    spec=RaySpec(both=arm=='ray_both')
    pro=dict(arm=arm,seed=seed,mode='fixed',spec=asdict(spec),train=t.TRAIN,val=t.VAL,
        epochs=EPOCHS,selection='none',objective='screen angular only',initial='fresh',
        test_opened=False,driver=t.digest(__file__),ray_code=t.digest(t.HERE/'screen_ray.py'),
        base=t.digest(t.HERE/'screen_train.py'))
    if (folder/'protocol.json').exists():
        assert json.loads((folder/'protocol.json').read_text())==pro
        if (folder/'complete.json').exists():return
    t.save(folder/'protocol.json',pro)
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed)
    model=LiquidRay(spec).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1.e-4,fused=True)
    t.bind_loss(gpu,'screen')
    step=t.RefStep(model,gpu)
    history=[]
    d=gpu.d
    for e in range(1,EPOCHS+1):
        start=time.perf_counter()
        lr=2e-5+9.e-5*(1+math.cos(math.pi*max(0,e-24)/(EPOCHS-24)))
        opt.param_groups[0]['lr']=lr
        order=torch.randperm(len(gpu.train),generator=gen)
        counts=torch.bincount(d.y['user'][d.tr[order]])
        assert torch.equal(counts,d.counts) and int(gpu.known[d.tr[order]].sum())==47466
        loss,norm=step.epoch(opt,order,poll)
        history.append(dict(epoch=e,seen=len(order),labeled=47466,updates=512,
            by_user={str(u):int(counts[u]) for u in t.TRAIN},lr=lr,mean_batch_loss=loss,
            max_grad_norm=norm,seconds=time.perf_counter()-start))
        if e%6==0:t.save(folder/'history.json',history)
        if e in (24,EPOCHS):
            t.save(folder/f'epoch{e}.pt',dict(model=model.state_dict(),spec=asdict(spec),
                arm=arm,seed=seed,mode='fixed',mean=d.mean,scale=d.scale,epoch=e))
    assert not gpu.effects[d.va.cuda()].any()
    gpu.effects.zero_()
    ans={'test_opened':False}
    pred={}
    for tag in ['epoch24','epoch72']:
        model.load_state_dict(torch.load(folder/(tag+'.pt'),map_location='cpu',weights_only=True)['model'])
        per=t.evaluate(gpu,model)
        ans[tag]=dict(per_user=per,score=float(np.mean(per)))
        pred[tag]=t.predict(gpu,model,d.va).cpu().numpy()
    np.savez_compressed(folder/'predictions.npz',**pred)
    t.save(folder/'complete.json',ans)
    print(folder.name,ans['epoch72']['score'],flush=True)


if __name__=='__main__':
    t.OUT.mkdir(exist_ok=True)
    with (t.OUT/'fixed.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        poll=t.poller()
        gpu,base,meta=t.load_screen(poll)
        gpu.patch=prepare(gpu)
        for seed in SEEDS:
            for arm in ('ray','ray_both'):fit(gpu,arm,seed,poll)

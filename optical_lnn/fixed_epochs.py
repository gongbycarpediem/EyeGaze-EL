"""New-seed check. Fit ten complete epochs without scoring or checkpoint selection."""
from dataclasses import asdict
import time
import argparse
import json
import msvcrt
import torch
from frontier_replay import setup_replay,select,replay,window_check,ROOT,save,digest
from refine_lnn import RefStep,policy
from optical_data import TRAIN,VAL

NEW=(5501,5502,5503)
FIXED=ROOT/'epoch10'


def fit(gpu,views,base,name,seed):
    cls,spec,gpu.patch=select(name,views,base)
    window_check(gpu,spec.length)
    policy.check_pause()
    path=FIXED/f'{name}_{seed}'
    path.mkdir(exist_ok=True)
    protocol=dict(arm=name,seed=seed,spec=asdict(spec),driver=digest(__file__),train=TRAIN,
        evaluation=VAL,test_opened=False,epochs=10,lr=2.e-4,lr_schedule='constant',
        batch=512,weight_decay=.0001,selection='none')
    if (path/'complete.json').exists():
        assert json.loads((path/'protocol.json').read_text())==protocol
        return
    save(path/'protocol.json',protocol)
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed)
    model=cls(spec).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=2.e-4,weight_decay=.0001,fused=True)
    step=RefStep(model,gpu)
    history=[]
    for epoch in range(1,11):
        started=time.perf_counter()
        policy.check_pause()
        order=torch.randperm(len(gpu.d.tr),generator=gen)
        count=torch.bincount(gpu.d.y['user'][gpu.d.tr[order]])
        assert torch.equal(count,gpu.d.counts)
        loss,norm=step.epoch(opt,order,lambda:None)
        history.append(dict(epoch=epoch,by_user={str(u):int(count[u]) for u in TRAIN},
            updates=512,seen=len(order),loss=loss,norm=norm,seconds=time.perf_counter()-started))
    save(path/'history.json',history)
    save(path/'epoch10.pt',dict(seed=seed,spec=asdict(spec),model=model.state_dict(),
        epoch=10,mean=gpu.d.mean,scale=gpu.d.scale))
    score=replay(gpu,views,base,name,path/'epoch10.pt')[0]
    val=gpu.d.score(score,gpu.d.x[gpu.d.va,50:],path/'predictions.npz')
    save(path/'complete.json',dict(seed=seed,selected=val,epoch=10,arm=name,
                                  weight_hash=digest(path/'epoch10.pt')))
    print(name,seed,val['all_deg'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arms',nargs='+')
    args=parser.parse_args()
    policy.DEST=ROOT
    FIXED.mkdir(exist_ok=True)
    with (FIXED/'lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        gpu,views,base=setup_replay()
        for arm in args.arms:
            for seed in NEW:
                fit(gpu,views,base,arm,seed)
                torch.cuda.empty_cache()

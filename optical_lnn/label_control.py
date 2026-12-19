"""Independent experiments only. Do not reuse any weight for the screen model."""
import json,os,math,time
from hashlib import sha256
import numpy as np
import torch
from zero_data import OUT,DATA,VAL,TRAIN,screen,save,digest,check
from zero_train import Pool,Step,ScreenNet,fingerprint,predict,SEEDS
from zero_residual import features
from zero_metrics import unit,angular

FOLDER=OUT.parent/'label_test'


def main():
    FOLDER.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    pool=Pool()
    a=pool.a
    models=json.loads((OUT/'calibration.json').read_text())['models']
    cuda=lambda x:torch.as_tensor(x,device='cuda')
    pool.geom=cuda(features(a,models,pool.geom.cpu().numpy()))
    meta=os.environ.get('OLD_TARGETS',DATA.parents[1]/'Eye_gaze_v0.9.500/data/targets.npz')
    with np.load(meta) as z:
        ids=np.flatnonzero((z['split']==0)&np.isfinite(z['nominal']).all(1))
        # The legacy cache orders users differently. Align by all four keys.
        lut={row:k for row,k in zip(zip(*(z[x][ids] for x in ('user','eye','index','timestamp'))),ids)}
        keys=zip(*(a[x][pool.train] for x in ('user','eye','index','ts')))
        pairs=[(t,lut[k]) for t,k in zip(pool.train,keys) if k in lut]
        tr,ix=np.array(pairs).T
        assert len(tr)==len(set(ix))==len(ids)==47466
        target=screen(a['xy'][tr])
        np.testing.assert_allclose(target,z['nominal'][ix],atol=1e-7,rtol=0)
        auto=unit(z['reference'][ix])
    assert np.unique(a['user'][tr]).tolist()==TRAIN
    assert np.all(a['split'][pool.k[tr].cpu().numpy()]==0)
    pool.tr=cuda(tr)
    valid=pool.val[a['stable'][pool.val]]
    user=a['user'][valid]
    trials={}
    for seed in SEEDS:
        for label,y in [('screen',target),('proxy',auto)]:
            tag=f'{label}_{seed}'
            assert not (FOLDER/(tag+'.pt')).exists()
            pool.target=cuda(y.astype(np.float32))
            torch.manual_seed(seed)
            net=ScreenNet('residual').cuda()
            gen=torch.Generator().manual_seed(seed)
            trial=dict(initial=fingerprint(net),label=label,seed=seed)
            opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.001,fused=True)
            step=Step(net,pool)
            rnd=sha256()
            hist=[]
            t0=time.perf_counter()
            for ep in range(1,121):
                check()
                opt.param_groups[0]['lr']=3e-5+.00057*(1+math.cos(math.pi*(ep-1)/119))/2
                order=torch.randperm(len(tr),generator=gen)
                rnd.update(order.numpy())
                rnd.update(torch.cuda.get_rng_state().numpy())
                loss,norm=step.epoch(opt,order)
                hist.append(loss)
            trial.update(loss_rad=hist,batches_and_rng=rnd.hexdigest(),final=fingerprint(net),
                         seconds=time.perf_counter()-t0)
            if label=='proxy':
                prior=trials[f'screen_{seed}']
                assert trial['initial']==prior['initial'] and trial['batches_and_rng']==prior['batches_and_rng']
            save(FOLDER/(tag+'.pt'),dict(state=net.state_dict(),arm='residual',label=label,seed=seed,epoch=120))
            yp=predict(net,pool,pool.val)[a['stable'][pool.val]]
            np.save(FOLDER/(tag+'.npy'),yp)
            error=angular(yp,screen(a['xy'][valid]))
            trial['macro']=float(np.mean([error[user==u].mean() for u in VAL]))
            trials[tag]=trial
            print(tag,trial['macro'],flush=True)
            save(FOLDER/'trials.json',trials)
    np.savez_compressed(FOLDER/'keys.npz',**{k:a[k][valid] for k in ('user','eye','index','ts')})
    save(FOLDER/'protocol.json',dict(train=TRAIN,val=VAL,train_n=len(tr),val_n=len(valid),
        train_by_user=np.bincount(a['user'][tr]).tolist(),epochs=120,seed_list=SEEDS,
        batches=math.ceil(len(tr)/512),arm='residual',meta=digest(meta),alignment=sha256(np.stack([tr,ix])).hexdigest(),
        label_hashes=dict(screen=sha256(target).hexdigest(),proxy=sha256(auto).hexdigest()),
        code=digest(__file__),feature_code=digest(OUT.parent/'zero_residual.py'),
        core_code=digest(OUT.parent/'zero_train.py'),base=pool.hashes))


if __name__=='__main__':main()

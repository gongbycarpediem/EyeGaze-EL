"""Replicate residual_6501 without loading *any* held-out record or image."""
import hashlib,json,math
import numpy as np
import torch
from zero_data import DATA,TRAIN,OUT,locate,screen,check,save
from zero_cal import calibrate,describe
from zero_residual import adjust
from zero_train import Step,ScreenNet,Pool,windows,fingerprint


def stream(u,s):
    assert u in TRAIN and s in (0,1)
    key=f'user{u}_eye{s}'
    with np.load(DATA/'full_training'/(key+'.npz')) as z:
        assert np.all(z['subject_role']=='train') and np.all(z.get('source_readable',True))
        time=z['timestamp_us']
        xy=z['screen_col_row']
        cal=z['calibration_fit_window']
        stable=z['stable_nominal_window']
        idx=z['index']
    cache=np.load(DATA/'full_images'/(key+'.npy'),mmap_mode='r')
    aux,images=[],[]
    for i in range(0,len(time),256):
        x,y=locate(torch.as_tensor(np.array(cache[i:i+256]),device='cuda'))
        aux.append(x.cpu().numpy())
        images.append(y.cpu().numpy())
    aux=np.concatenate(aux)
    m=calibrate(aux[cal],xy[cal])
    return dict(index=idx,ts=time,user=np.full(len(time),u),eye=np.full(len(time),s),
                split=np.zeros(len(time),int),stable=stable,xy=xy,patch=np.concatenate(images),
                geo=adjust(describe(aux,m),m))


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    chunks=[]
    for u in TRAIN:
        check()
        for side in (0,1):chunks.append(stream(u,side))
        print('read',u,flush=True)
    a={k:np.concatenate([x[k] for x in chunks]) for k in chunks[0]}
    del chunks
    pool=Pool.__new__(Pool)
    cuda=lambda x:torch.as_tensor(x,device='cuda')
    pool.geom,pool.patch=map(cuda,(a['geo'],a['patch']))
    pool.k,pool.dt,pool.live=map(cuda,windows(a))
    tr=np.flatnonzero(a['stable'])
    pool.tr=cuda(tr)
    pool.target=cuda(screen(a['xy'][tr]).astype('f4'))
    assert len(tr)==51001 and len(a['user'])==261663 and np.unique(a['user']).tolist()==TRAIN
    seed=6501
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed)
    net=ScreenNet('residual').cuda()
    initial=fingerprint(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.001,fused=True)
    step=Step(net,pool)
    hist=[]
    for ep in range(1,121):
        check()
        opt.param_groups[0]['lr']=3e-5+.00057*(1+math.cos(math.pi*(ep-1)/119))/2
        err,norm=step.epoch(opt,torch.randperm(len(tr),generator=gen))
        hist.append(err)
    # Only after the fit, access the original run's hashes and epoch losses.
    final=fingerprint(net)
    path=OUT/'residual_6501'
    r=json.loads((path/'complete.json').read_text('utf-8'))
    ref=json.loads((path/'history.json').read_text('utf-8'))
    result=dict(users=TRAIN,seed=seed,arm='residual',epochs=len(hist),opened_held_streams=0,
                targets_each_epoch=len(tr),initial=initial,final=final,
                identical_initial=initial==r['initial_sha256'],identical_final=final==r['final_sha256'],
                epoch_loss_max_diff_rad=float(np.max(abs(np.array(hist)-[x['loss_rad'] for x in ref]))))
    print(result)
    if not (OUT/'train_only.json').exists():save(OUT/'train_only.json',result)
    assert result['identical_initial'] and result['identical_final'] and result['epoch_loss_max_diff_rad']==0


if __name__=='__main__':main()

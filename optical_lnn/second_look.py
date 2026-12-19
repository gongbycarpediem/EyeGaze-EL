"""Repeat the same image measurement around the contour consensus."""
import json
import numpy as np
import torch
from pupil_evidence import ROOT,Data,SOURCE,TRAIN,VAL,features,save,digest,policy,K,P


def consensus(patch):
    geom=patch[...,:K*P].float().unflatten(-1,(K,P))
    weights=(geom[...,5]*4.+geom[...,6]*4.-20.*(1.-geom[...,9])).softmax(-1)
    return (weights[...,None]*geom[...,:2]).sum(-2)


@torch.no_grad()
def second(im,xy,patch):
    shift=consensus(patch).half()
    return torch.cat([features(im,xy+shift.float()),shift],-1)


def prepare():
    policy.DEST=ROOT
    policy.check_pause()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    d=Data(SOURCE.resolve())
    old=SOURCE.parent/'Eye_gaze_v0.9.499/data'
    dest=ROOT/'recentered.npy'
    if (ROOT/'recentered.json').is_file(): raise FileExistsError(dest)
    meta=json.loads((ROOT/'evidence.json').read_text())
    assert digest(ROOT/'evidence.npy')==meta['cache']
    data=np.load(ROOT/'evidence.npy',mmap_mode='r')
    seen=np.zeros(len(d.x),int)
    arr=np.lib.format.open_memmap(dest,mode='w+',dtype=np.float16,shape=(len(d.x),data.shape[-1]+2))
    for u in TRAIN+VAL:
        for eye in (0,1):
            policy.check_pause()
            name=f'user{u}_eye{eye}'
            pos=torch.where((d.y['user']==u)&(d.y['eye']==eye))[0].numpy()
            with np.load(old/'full_training'/(name+'.npz')) as z:
                role=z['subject_role']
                readable=z.get('source_readable',np.ones(len(role),bool))
                ids=np.flatnonzero((role==('train' if u in TRAIN else 'validation'))&readable)
                assert np.array_equal(d.y['timestamp'][pos],z['timestamp_us'][ids])
                assert np.array_equal(d.y['index'][pos],z['index'][ids])
            ims=np.load(old/'full_images'/(name+'.npy'),mmap_mode='r')
            for j in range(0,len(ids),256):
                sl=slice(j,j+256)
                idx=pos[sl]
                hi=torch.from_numpy(ims[ids[sl]]).cuda()
                orig=torch.from_numpy(data[idx]).cuda()
                xy=d.x[idx,48:50].cuda()
                if u in VAL: assert torch.equal(features(hi,xy),orig)
                f=second(hi,xy,orig).cpu().numpy()
                assert np.isfinite(f).all()
                arr[idx]=f
                seen[idx]+=1
            print(name,len(ids),flush=True)
    assert (seen==1).all()
    arr.flush()
    save(ROOT/'recentered.json',dict(code=digest(__file__),cache=digest(dest),parent=meta['cache'],
                                    all_val_evidence_reproduced=True,test_opened=False))


if __name__=='__main__': prepare()

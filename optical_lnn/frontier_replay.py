"""Recompute saved development predictions using only optical inputs and weights."""
from dataclasses import asdict
import numpy as np
import torch
import json
import hashlib
from collections import Counter
from pathlib import Path
from contour_lnn import Contour,config,setup
from refine_lnn import Refine,get_spec,load_shift
from rim_lnn import Rim,rim_spec,rim_cache
from fusion_lnn import Fusion,compress,fusion_spec
from second_look import consensus
from verify_six import ROOT,SEEDS,window_check,metrics,Data,SOURCE,save,digest
from optical_data import VAL,TRAIN
from audit_liquid import load, audit


def setup_replay():
    gpu,store,base=setup(lambda:None)
    shift=load_shift()
    rim=rim_cache(store)
    views={'basic':store,'shift':shift,'rim':rim,'join':compress(shift,rim)}
    return gpu,views,base


def select(name,views,base):
    if name.startswith('join'):
        return Fusion,fusion_spec(name,base),views['join']
    if name.startswith('rim'):
        return Rim,rim_spec(name,base),views['rim']
    if name.startswith(('fits','rays')):
        spec=config(name,base)
        return Contour,spec,views['basic'] if spec.profiles else views['basic'][:,:60].contiguous()
    spec=get_spec(name,base)
    return Refine,spec,views['shift'] if spec.shifted else views['basic']


@torch.no_grad()
def replay(gpu,views,base,name,path,mirrors=1):
    w=torch.load(path,map_location='cpu',weights_only=True)
    cls,spec,gpu.patch=select(name,views,base)
    assert asdict(spec)==w['spec'] and torch.equal(w['mean'],gpu.d.mean) and torch.equal(w['scale'],gpu.d.scale)
    if spec.length not in gpu.windows:
        window_check(gpu,spec.length)
    net=cls(spec).cuda().eval()
    net.load_state_dict(w['model'])
    all_views=[]
    for idx in gpu.d.va.split(512):
        args=gpu.inputs(idx.cuda(),spec)
        pred=[]
        for k in range(mirrors):
            args[-1][:,2]=k
            pred.append(net(*args))
        all_views.append(torch.stack(pred))
    return torch.cat(all_views,dim=1).cpu()


def audit_inputs(d):
    meta=load(SOURCE/'experiments/ssm/protocol.json')
    hist=load(SOURCE/'experiments/ssm/history.json')
    assert meta['TRAIN']==TRAIN and meta['VAL']==VAL and not meta['test_opened']
    assert len(hist)>=27
    counts={str(u):int(d.counts[u]) for u in TRAIN}
    assert all(r['frames_seen']==len(d.tr) and r['users_seen']==counts for r in hist)
    # Only exact duplicates at the low-resolution representation are tested.
    x=np.load(SOURCE/'data/images96.npy',mmap_mode='r')
    seen={hashlib.sha256(x[k]).digest() for k in d.tr.tolist()}
    hit=np.array([hashlib.sha256(x[k]).digest() in seen for k in d.va.tolist()])
    return dict(backbone_epochs_checked=len(hist),selected_epoch=27,backbone_val_selected=True,
                lowres_train_unique=len(seen),lowres_exact_matches=int(hit.sum()),
                lowres_scored_matches=int((hit&d.y['reference'][d.va].isfinite().all(1).numpy()).sum()))


@torch.no_grad()
def zero_centers(gpu,views):
    idx=gpu.d.va.cuda()
    xy=gpu.center[idx]
    shift=views['shift'][idx]
    return dict(backbone=xy.cpu(),optical1=(xy+consensus(views['basic'][idx])).cpu(),
                optical2=(xy+shift[:,-2:].float()+consensus(shift)).cpu())


def verify_one(gpu,views,base,path,mirrors):
    d=gpu.d
    row,orig=audit(d,path)
    name=path.name.rsplit('_',1)[0]
    pred=replay(gpu,views,base,name,path/'best.pt',mirrors)
    error=(pred[0]-orig).abs().max().item()
    assert error<=.0001,error
    row.update(cache_max_px=error,epoch5=load(path/'history.json')[4]['val']['all_deg'])
    return row,pred[0],pred.mean(0)


if __name__=='__main__':
    torch.set_num_threads(2)
    d=Data(SOURCE.resolve())
    r=audit_inputs(d)
    print(r)
    save(ROOT/'input_checks.json',r)

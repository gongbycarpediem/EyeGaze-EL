"""Fixed optical view averaging. Reconstruct native-image and repeated-frame LNNs."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from optical_data import Data,SOURCE,digest
from native_crops import CACHE
from fit_optical import HERE,save
from explore_robust import RobustLiquid,RobustSpec,Pool
from explore_motion import MotionLiquid,MotionSpec
from explore_symmetry import SymLiquid,SymSpec
import run_optical_queue as policy


def variants(s):
    offsets=[(0,0)]
    if s.jitter:
        offsets.extend([(0,1),(0,-1),(1,0),(-1,0)])
    mirrors=range(8 if getattr(s,"diagonal",False) else 4 if getattr(s,"vertical",False) else 2 if s.flip else 1)
    return [(x,y,m) for x,y in offsets for m in mirrors]


@torch.no_grad()
def center_views(model,args):
    """Input tuple contains normalized optical features, optical centers, time,
    validity mask and 32x32 local patches. All views have equal weight."""
    pred=[]
    keys=variants(model.spec)
    for key in keys:
        fx=torch.tensor(key,dtype=torch.long,device=args[0].device).expand(len(args[0]),3)
        pred.append(model(*args,fx))
    out=torch.stack(pred)
    n=sum(x==y==0 for x,y,_ in keys)
    return out[0],out.mean(0),out[:n].mean(0)


@torch.no_grad()
def run(group):
    folder=HERE/(group+"_runs")
    policy.DEST=folder
    policy.check_pause()
    status=json.loads((folder/"status.json").read_text())
    if status["status"]!="completed":
        raise ValueError("Need complete history, repeat and fixed-clock runs")
    name=status["winner"]
    cls,speccls={"motion":(MotionLiquid,MotionSpec), "robust":(RobustLiquid,RobustSpec),
                 "symmetry":(SymLiquid,SymSpec)}[group]
    torch.set_num_threads(2)
    d=Data(SOURCE.resolve())
    gpu=Pool(d,SOURCE,lambda:None)
    sha=digest(CACHE/"native.npy")
    gpu.patch=torch.from_numpy(np.load(CACHE/"native.npy")).cuda()
    gpu.effects=torch.zeros((len(d.x),3),dtype=torch.long,device="cuda")
    result=dict(group=group,chosen=name,test_opened=False,arms={})
    for arm in [name,name+"_repeat",name+"_fixed"]:
        metrics=[]
        ps=[]
        mirrors=[]
        for seed in (3407,3408,3409):
            path=folder/f"{arm}_{seed}"
            w=torch.load(path/"best.pt",map_location="cpu",weights_only=True)
            spec=speccls(**w["spec"])
            assert sha==spec.cache_hash and torch.equal(w["mean"],d.mean) and torch.equal(w["scale"],d.scale)
            net=cls(spec).cuda().eval()
            net.load_state_dict(w["model"])
            gpu.window(spec.length)
            original=[]
            viewed=[]
            flipped=[]
            for j,ids in enumerate(d.va.split(512)):
                if j%16==0:policy.check_pause()
                solo,multi,flip=center_views(net,gpu.inputs(ids.cuda(),spec)[:-1])
                original.append(solo)
                viewed.append(multi)
                flipped.append(flip)
            original=torch.cat(original).cpu()
            with np.load(path/"predictions.npz") as z:
                torch.testing.assert_close(original,torch.from_numpy(z["center"]),atol=.0003,rtol=0)
            pred=torch.cat(viewed).cpu()
            ps.append(pred)
            mirrors.append(torch.cat(flipped).cpu())
            metrics.append(dict(seed=seed,val=d.score(pred,d.x[d.va,50:]),
                                reflection_val=d.score(mirrors[-1],d.x[d.va,50:])))
        ensemble=d.score(torch.stack(ps).mean(0),d.x[d.va,50:])
        mirror_score=d.score(torch.stack(mirrors).mean(0),d.x[d.va,50:])
        result["arms"][arm]=dict(views=variants(spec),rows=metrics,ensemble=ensemble,
                                 reflection_ensemble=mirror_score)
        print(arm,[round(r["val"]["all_deg"],5) for r in metrics],ensemble["all_deg"],flush=True)
    save(folder/"views.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group",choices=["robust","motion","symmetry"],required=True)
    run(p.parse_args().group)

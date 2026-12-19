"""Change only the inference clock on identical trained weights, without refitting."""
from dataclasses import replace
import json
import numpy as np
import torch
from replay_views import (HERE, Data, SOURCE, CACHE, Pool, MotionLiquid, MotionSpec,
                          SymLiquid, SymSpec, save, policy, digest)
from fit_liquid import validate


@torch.no_grad()
def probe():
    torch.set_num_threads(2)
    d=Data(SOURCE.resolve())
    gpu=Pool(d,SOURCE,lambda:None)
    sha=digest(CACHE/"native.npy")
    gpu.patch=torch.from_numpy(np.load(CACHE/"native.npy")).cuda()
    gpu.effects=torch.zeros((len(d.x),3),device="cuda",dtype=torch.long)
    results={}
    for family,cls,spec_class in (("motion",MotionLiquid,MotionSpec),("symmetry",SymLiquid,SymSpec)):
        root=HERE/(family+"_runs")
        policy.DEST=root
        policy.check_pause()
        status=json.loads((root/"status.json").read_text())
        for k in [status["winner"],status["winner"]+"_fixed"]:
            rows=[]
            for seed in [3407,3408,3409]:
                path=root/f"{k}_{seed}"
                w=torch.load(path/"best.pt",map_location="cpu",weights_only=True)
                spec=spec_class(**w["spec"])
                assert sha==spec.cache_hash
                gpu.window(spec.length)
                net=cls(spec).cuda().eval()
                net.load_state_dict(w["model"])
                trained=validate(net,gpu,policy.check_pause)
                net.spec=replace(spec,fixed=not spec.fixed)
                swapped=validate(net,gpu,policy.check_pause)
                orig=json.loads((path/"complete.json").read_text())["selected"]["all_deg"]
                assert abs(trained["all_deg"]-orig)<1e-6
                rows.append(dict(seed=seed,trained=trained["all_deg"],swapped=swapped["all_deg"],
                                 difference=swapped["all_deg"]-trained["all_deg"]))
            results[k]=rows
            print(k,[x["difference"] for x in rows])
    save(HERE/"clock_probe.json",results)


if __name__=="__main__":
    probe()

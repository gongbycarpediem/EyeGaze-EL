"""Optical LNN ablations on native and downsampled versions of identical frames."""
import argparse
from dataclasses import dataclass, replace, asdict
import json
import msvcrt
import os
import time
import numpy as np
import torch
from torch import nn
import fit_liquid as engine
from liquid_optical import Spec, GPUData, Liquid
from native_crops import CACHE, OUT, SOURCE, Data, save, digest
import run_optical_queue as policy


@dataclass(frozen=True)
class NativeSpec(Spec):
    resolution: str = "native"
    relative: bool = False
    adaptive: bool = False
    driver_hash: str = ""
    cache_hash: str = ""


class NativeLiquid(Liquid):
    def __init__(self, spec):
        super().__init__(spec)
        self.patch=nn.Sequential(nn.Linear(1024,32),nn.SiLU())
        if spec.adaptive:
            self.rate=nn.Linear(2*spec.width,spec.width)
            nn.init.zeros_(self.rate.weight)
            with torch.no_grad():
                self.rate.bias.copy_(torch.linspace(-2.,2.,spec.width))

    def forward(self,x,xy,dt,active,patch):
        if self.spec.relative:
            # Remove absolute XY and encoder features, retain optical quality.
            x=torch.cat((torch.zeros_like(x[:,:,:50]),x[:,:,50:]),dim=-1)
        if not self.spec.adaptive:
            return super().forward(x,xy,dt,active,patch)
        dt=dt.unsqueeze(-1)
        if self.spec.fixed:
            dt=(dt>0).float()
        motion=torch.where(dt>0,(torch.diff(xy,dim=1,prepend=xy[:,:1])/4).asinh(),0.)
        z=self.project(torch.cat((x,motion,dt,self.patch(patch)),-1))
        h=torch.zeros_like(z[:,0])
        for t in range(z.size(1)):
            both=torch.cat((z[:,t],h),-1)
            u,v,a,b=self.cell(both).chunk(4,-1)
            gap=dt[:,t]
            update=torch.lerp(u.tanh(),v.tanh(),torch.sigmoid(a*gap+b))
            # Learned retention changes with the input and previous state.
            retain=torch.where(gap>0,torch.exp(-gap*torch.nn.functional.softplus(self.rate(both))),0.)
            h=torch.where(active[:,t,None],torch.lerp(update,h,retain),h)
        return xy[:,-1]+8*self.readout(h).tanh()


def run():
    policy.DEST=OUT
    clock=0.
    def poll():
        nonlocal clock
        if time.monotonic()-clock>=1:
            policy.check_pause()
            clock=time.monotonic()
    info=dict(pid=os.getpid(),started=policy.utc(),status="preparing",models={},test_opened=False)
    def publish(**kw):
        info.update(updated=policy.utc(),**kw)
        save(OUT/"status.json",info)
    publish()
    try:
        poll()
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("highest")
        assert torch.cuda.is_available()
        data=Data(SOURCE.resolve())
        save(OUT/"baseline.json",data.baseline())
        gpu=GPUData(data,SOURCE,poll)
        manifest=json.loads((CACHE/"complete.json").read_text())
        assert not manifest["test_opened"] and manifest["frames"]==len(data.x)
        assert manifest["code"]==digest(OUT.parent/"native_crops.py")
        tiles={}
        for key in ("native","low"):
            path=CACHE/(key+".npy")
            assert digest(path)==manifest["cache_sha256"][key]
            tiles[key]=torch.from_numpy(np.load(path)).cuda()
            assert tiles[key].shape==(303632,1024)
        # This standalone process injects only the model, keeping the exact
        # optimizer, sample order, selection rules and rollback implementation.
        engine.Liquid=NativeLiquid
        def experiment(name,spec,seed):
            key=f"{name}_{seed}"
            spec=replace(spec,driver_hash=digest(__file__),cache_hash=manifest["cache_sha256"][spec.resolution])
            gpu.patch=tiles[spec.resolution]
            publish(status="training",active=key,spec=asdict(spec),epoch=0,best_deg=None,
                    best_epoch=None,last_deg=None,last_action=None,seconds=None)
            result=engine.fit(gpu,OUT/key,spec,seed,poll,publish)
            val=result["selected"]
            info["models"][key]={k:result[k] for k in ("epochs","best_epoch")}
            info["models"][key].update({k:val[k] for k in ("all_deg","high_deg","legacy_deg","coverage")})
            publish()
            torch.cuda.empty_cache()
            return val["all_deg"]
        specs=dict(native4=NativeSpec(),relative4=NativeSpec(relative=True))
        scores={k:experiment(k,spec,3407) for k,spec in specs.items()}
        base=min(scores,key=scores.get)
        specs["adaptive4"]=replace(specs[base],adaptive=True)
        scores["adaptive4"]=experiment("adaptive4",specs["adaptive4"],3407)
        # Replicate both the standard and adaptive CfC against each other.
        means={}
        for key in (base,"adaptive4"):
            scores2=[experiment(key,specs[key],seed) for seed in (3408,3409)]
            means[key]=(sum(scores2)+scores[key])/3
        winner=min(means,key=means.get)
        publish(winner=winner,means=means)
        for seed in (3407,3408,3409):
            for ablation,change in [("repeat",dict(repeat=True)),("low",dict(resolution="low")),
                                     ("fixed",dict(fixed=True))]:
                experiment(winner+"_"+ablation,replace(specs[winner],**change),seed)
        publish(status="completed",active=None)
    except BaseException as e:
        publish(status="stopped" if isinstance(e,(KeyboardInterrupt,SystemExit)) else "failed",reason=repr(e))
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-lnn-only",required=True,action="store_true")
    parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with (OUT/"fit.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        run()

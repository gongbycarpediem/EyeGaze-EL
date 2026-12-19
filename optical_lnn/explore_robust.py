"""Adaptive CfC with train-only optical translations. No reference-based crops."""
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
from explore_native import NativeLiquid,NativeSpec
from liquid_optical import GPUData
from native_crops import CACHE, SOURCE, Data, save, digest
import run_optical_queue as policy

OUT=engine.HERE/"robust_runs"


@dataclass(frozen=True)
class RobustSpec(NativeSpec):
    relative: bool = True
    adaptive: bool = True
    jitter: bool = False
    flip: bool = False
    limit: float = 24.
    parent_hash: str = ""


class RobustLiquid(NativeLiquid):
    def __init__(self,spec):
        super().__init__(spec)
        self.patch=nn.Sequential(nn.Linear(26*26,32),nn.SiLU())
        # Only the three quality features, center differences and dt are used.
        self.project=nn.Linear(3+2+1+32,spec.width)
        self.register_buffer("axis",torch.arange(3,29))
        self.register_buffer("spacing",torch.tensor([346./192.,260./128.]))

    def forward(self,x,xy,dt,active,patch,effects):
        # An integer crop shift corresponds exactly to the same native-pixel
        # shift of the anchor. One common transform across the entire window.
        ix,iy,mirror=effects.unbind(-1)
        xs=torch.where(mirror[:,None]>0,31-self.axis,self.axis)+ix[:,None]
        ys=self.axis+iy[:,None]
        loc=(32*ys[:,:,None]+xs[:,None,:]).flatten(1)
        crop=patch.gather(2,loc[:,None,:].expand(-1,x.shape[1],-1))
        # Renormalize after cropping to remove any dependence on outer borders.
        sd,mu=torch.std_mean(crop,dim=-1,unbiased=False,keepdim=True)
        crop=((crop-mu)/sd.clamp_min(.1)).clamp(-5,5)
        sign=torch.stack([1-2*mirror,torch.ones_like(mirror)],-1)
        anchor=xy[:,-1]+effects[:,:2]*self.spacing
        dt=dt.unsqueeze(-1)
        if self.spec.fixed:
            dt=(dt>0).float()
        diff=torch.diff(xy,dim=1,prepend=xy[:,:1])*sign[:,None]
        motion=torch.where(dt>0,(diff/4).asinh(),0.)
        z=self.project(torch.cat((x[:,:,50:],motion,dt,self.patch(crop)),-1))
        h=torch.zeros_like(z[:,0])
        for t in range(z.size(1)):
            both=torch.cat((z[:,t],h),-1)
            u,v,a,b=self.cell(both).chunk(4,-1)
            gap=dt[:,t]
            update=torch.lerp(u.tanh(),v.tanh(),torch.sigmoid(a*gap+b))
            retain=torch.where(gap>0,torch.exp(-gap*nn.functional.softplus(self.rate(both))),0.)
            h=torch.where(active[:,t,None],torch.lerp(update,h,retain),h)
        return anchor + sign*self.spec.limit*(self.readout(h)*(8/self.spec.limit)).tanh()


class Pool(GPUData):
    def inputs(self,ids,spec):
        return (*super().inputs(ids,spec),self.effects[ids])


class RandomizedStep(engine.Step):
    def __init__(self,model,gpu):
        self.gpu=gpu
        self.spec=model.spec
        gpu.effects.zero_()
        super().__init__(model,gpu)

    def epoch(self,opt,order,poll):
        # Generated outside CUDA graph capture. CUDA RNG resumes at the
        # previous complete epoch. VAL effects always remain exactly zero.
        n=len(order)
        shift=torch.randint(-3,4,(n,2),device="cuda")
        use=torch.rand(n,1,device="cuda") < .5
        flip=torch.randint(0,2,(n,1),device="cuda")
        ab=torch.cat([shift*use*int(self.spec.jitter),flip*int(self.spec.flip)],1)
        self.gpu.effects[self.gpu.train]=ab
        return super().epoch(opt,order,poll)


def run():
    policy.DEST=OUT
    clock=0.
    def poll():
        nonlocal clock
        if time.monotonic()-clock>1:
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
        d=Data(SOURCE.resolve())
        save(OUT/"baseline.json",d.baseline())
        gpu=Pool(d,SOURCE,poll)
        m=json.loads((CACHE/"complete.json").read_text())
        sha=digest(CACHE/"native.npy")
        assert sha==m["cache_sha256"]["native"] and not m["test_opened"]
        gpu.patch=torch.from_numpy(np.load(CACHE/"native.npy")).cuda()
        gpu.effects=torch.zeros((len(d.x),3),device="cuda",dtype=torch.long)
        engine.Liquid=RobustLiquid
        engine.Step=RandomizedStep
        base=RobustSpec(driver_hash=digest(__file__),parent_hash=digest(engine.HERE/"explore_native.py"),
                        cache_hash=sha)
        def experiment(name,spec,seed):
            key=f"{name}_{seed}"
            publish(status="training",active=key,spec=asdict(spec),epoch=0,best_deg=None,
                    best_epoch=None,last_deg=None,last_action=None,seconds=None)
            result=engine.fit(gpu,OUT/key,spec,seed,poll,publish)
            assert not gpu.effects[d.va.cuda()].any()
            val=result["selected"]
            info["models"][key]={k:result[k] for k in ("epochs","best_epoch")}
            info["models"][key].update({k:val[k] for k in ("all_deg","high_deg","legacy_deg","coverage")})
            publish()
            torch.cuda.empty_cache()
            return val["all_deg"]
        specs=dict(shift4=replace(base,jitter=True),clean4=base,
                   mirror4=replace(base,jitter=True,flip=True))
        scores={k:experiment(k,spec,3407) for k,spec in specs.items()}
        means={}
        for key in sorted(specs,key=scores.get):
            extra=[experiment(key,specs[key],s) for s in (3408,3409)]
            means[key]=(sum(extra)+scores[key])/3
        winner=min(means,key=means.get)
        publish(winner=winner,means=means)
        for s in (3407,3408,3409):
            for mode in ("repeat","fixed"):
                experiment(winner+"_"+mode,replace(specs[winner],**{mode:True}),s)
        publish(status="completed",active=None)
    except BaseException as e:
        publish(status="stopped" if isinstance(e,(SystemExit,KeyboardInterrupt)) else "failed",reason=repr(e))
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

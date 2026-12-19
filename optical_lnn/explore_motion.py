"""CfC history decay conditioned on observed optical displacement."""
import argparse
from dataclasses import dataclass, asdict, replace
import json
import msvcrt
import os
import time
import torch
import numpy as np
from torch.nn import functional as F
from explore_robust import (engine, RobustSpec, RobustLiquid, RandomizedStep,
                            Pool, Data, SOURCE, CACHE, policy, digest, save)

OUT=engine.HERE/"motion_runs"


@dataclass(frozen=True)
class MotionSpec(RobustSpec):
    jitter: bool=True
    flip: bool=True
    vertical: bool=False
    forget: bool=True
    robust_hash: str=""


class MotionLiquid(RobustLiquid):
    def __init__(self,spec):
        super().__init__(spec)
        if spec.forget:
            self.decay=torch.nn.Parameter(torch.full((spec.width,),-2.5))

    def forward(self,x,xy,dt,active,patch,effects):
        ix,iy,code=effects.unbind(-1)
        mx,my=(code&1),((code>>1)&1)
        xs=torch.where(mx[:,None]>0,31-self.axis,self.axis)+ix[:,None]
        ys=torch.where(my[:,None]>0,31-self.axis,self.axis)+iy[:,None]
        loc=(32*ys[:,:,None]+xs[:,None,:]).flatten(1)
        crop=patch.gather(2,loc[:,None,:].expand(-1,x.size(1),-1))
        sd,mu=torch.std_mean(crop,dim=-1,unbiased=False,keepdim=True)
        crop=((crop-mu)/sd.clamp_min(.1)).clamp(-5,5)
        sign=torch.stack([1-2*mx,1-2*my],-1)
        anchor=xy[:,-1]+effects[:,:2]*self.spacing
        dt=dt.unsqueeze(-1)
        if self.spec.fixed:
            dt=(dt>0).float()
        delta=torch.diff(xy,dim=1,prepend=xy[:,:1])*sign[:,None]
        motion=torch.where(dt>0,(delta/4).asinh(),0.)
        z=self.project(torch.cat((x[:,:,50:],motion,dt,self.patch(crop)),-1))
        h=torch.zeros_like(z[:,0])
        if self.spec.forget:
            # No gaze or motion labels. Decay each previous hidden channel
            # according to the change of the optical center and learned rates.
            intensity=motion.square().sum(-1,keepdim=True)
            carry=torch.exp(-intensity*F.softplus(self.decay))
        for t in range(z.size(1)):
            prev=h*carry[:,t] if self.spec.forget else h
            both=torch.cat((z[:,t],prev),-1)
            u,v,a,b=self.cell(both).chunk(4,-1)
            gap=dt[:,t]
            update=torch.lerp(u.tanh(),v.tanh(),torch.sigmoid(a*gap+b))
            retain=torch.where(gap>0,torch.exp(-gap*F.softplus(self.rate(both))),0.)
            h=torch.where(active[:,t,None],torch.lerp(update,prev,retain),h)
        return anchor+sign*self.spec.limit*(self.readout(h)*(8/self.spec.limit)).tanh()


class StepV(RandomizedStep):
    def epoch(self,opt,order,poll):
        n=len(order)
        shift=torch.randint(-3,4,(n,2),device="cuda")
        use=torch.rand(n,1,device="cuda") < .5
        # Identical number of draws, same horizontal bit as mirror4.
        flip=torch.randint(0,4 if self.spec.vertical else 2,(n,1),device="cuda")
        self.gpu.effects[self.gpu.train]=torch.cat([shift*use,flip],1)
        return super(RandomizedStep,self).epoch(opt,order,poll)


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
        engine.Liquid=MotionLiquid
        engine.Step=StepV
        base=MotionSpec(driver_hash=digest(__file__),parent_hash=digest(engine.HERE/"explore_native.py"),
                        robust_hash=digest(engine.HERE/"explore_robust.py"),cache_hash=sha)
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
        specs=dict(motion4=base,reflect4=replace(base,vertical=True,forget=False),
                   reflect_motion4=replace(base,vertical=True))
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
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start-lnn-only",required=True,action="store_true")
    p.parse_args()
    OUT.mkdir(exist_ok=True)
    with (OUT/"fit.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        run()

"""Compare ordinary/adaptive CfC under matched optical symmetry augmentation."""
import argparse
from dataclasses import dataclass, replace, asdict
import json
import msvcrt
import os
import time
import torch
from torch.nn import functional as F
import numpy as np
from explore_motion import (MotionLiquid,MotionSpec,StepV,Pool,Data,engine,policy,
                            CACHE,SOURCE,digest,save)

OUT=engine.HERE/"symmetry_runs"


@dataclass(frozen=True)
class SymSpec(MotionSpec):
    vertical: bool=True
    forget: bool=False
    diagonal: bool=True
    plain: bool=False
    motion_hash: str=""


class SymLiquid(MotionLiquid):
    def __init__(self,spec):
        assert not spec.forget
        super().__init__(spec)
        if spec.plain:
            del self.rate

    def forward(self,x,xy,dt,active,patch,effects):
        ix,iy,code=effects.unbind(-1)
        mx,my=(code&1),((code>>1)&1)
        swap=(code&4)>0
        xs=torch.where(mx[:,None]>0,31-self.axis,self.axis)+ix[:,None]
        ys=torch.where(my[:,None]>0,31-self.axis,self.axis)+iy[:,None]
        loc=32*ys[:,:,None]+xs[:,None,:]
        loc=torch.where(swap[:,None,None],loc.transpose(1,2),loc).flatten(1)
        crop=patch.gather(2,loc[:,None,:].expand(-1,x.size(1),-1))
        sd,mu=torch.std_mean(crop,dim=-1,unbiased=False,keepdim=True)
        crop=((crop-mu)/sd.clamp_min(.1)).clamp(-5,5)
        sign=torch.stack([1-2*mx,1-2*my],-1)
        anchor=xy[:,-1]+effects[:,:2]*self.spacing
        dt=dt.unsqueeze(-1)
        if self.spec.fixed:
            dt=(dt>0).float()
        delta=torch.diff(xy,dim=1,prepend=xy[:,:1])*sign[:,None]
        # Transpose in grid coordinates, accounting for the anisotropic
        # mapping between the 96x64 feature plane and 346x260 native pixels.
        delta=torch.where(swap[:,None,None],(delta/self.spacing).flip(-1)*self.spacing,delta)
        motion=torch.where(dt>0,(delta/4).asinh(),0.)
        z=self.project(torch.cat((x[:,:,50:],motion,dt,self.patch(crop)),-1))
        h=torch.zeros_like(z[:,0])
        for t in range(z.size(1)):
            both=torch.cat((z[:,t],h),-1)
            u,v,a,b=self.cell(both).chunk(4,-1)
            gap=dt[:,t]
            update=torch.lerp(u.tanh(),v.tanh(),torch.sigmoid(a*gap+b))
            if not self.spec.plain:
                retain=torch.where(gap>0,torch.exp(-gap*F.softplus(self.rate(both))),0.)
                update=torch.lerp(update,h,retain)
            h=torch.where(active[:,t,None],update,h)
        delta=self.spec.limit*(self.readout(h)*(8/self.spec.limit)).tanh()
        delta=torch.where(swap[:,None],(delta/self.spacing).flip(-1)*self.spacing,delta)
        return anchor+sign*delta


GraphStep=engine.Step
class SymStep(StepV):
    def epoch(self,opt,order,poll):
        n=len(order)
        shift=torch.randint(-3,4,(n,2),device="cuda")
        use=torch.rand(n,1,device="cuda") < .5
        transform=torch.randint(0,8 if self.spec.diagonal else 4,(n,1),device="cuda")
        self.gpu.effects[self.gpu.train]=torch.cat([shift*use,transform],1)
        return GraphStep.epoch(self,opt,order,poll)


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
        engine.Liquid=SymLiquid
        engine.Step=SymStep
        base=SymSpec(driver_hash=digest(__file__),parent_hash=digest(engine.HERE/"explore_native.py"),
                     robust_hash=digest(engine.HERE/"explore_robust.py"),
                     motion_hash=digest(engine.HERE/"explore_motion.py"),cache_hash=sha)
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
        specs=dict(diagonal4=base,plain4=replace(base,plain=True),
                   plain_reflect4=replace(base,plain=True,diagonal=False))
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

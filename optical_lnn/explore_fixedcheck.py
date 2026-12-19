"""Complete the 2x2 history x clock ablation for the best fixed-clock CfC."""
import argparse
from dataclasses import replace
import json
import msvcrt
import os
import torch
import numpy as np
from explore_symmetry import (SymSpec, SymLiquid, SymStep, Pool, Data, SOURCE,
                              CACHE, policy, engine, save, digest)

OUT=engine.HERE/"fixedcheck_runs"


def run():
    policy.DEST=OUT
    info=dict(pid=os.getpid(),started=policy.utc(),status="preparing",models={},
              script=digest(__file__),test_opened=False)
    def publish(**kw):
        info.update(updated=policy.utc(),**kw)
        save(OUT/"status.json",info)
    publish()
    try:
        torch.set_num_threads(2)
        policy.check_pause()
        d=Data(SOURCE.resolve())
        gpu=Pool(d,SOURCE,policy.check_pause)
        sha=digest(CACHE/"native.npy")
        gpu.patch=torch.from_numpy(np.load(CACHE/"native.npy")).cuda()
        gpu.effects=torch.zeros((len(d.x),3),device="cuda",dtype=torch.long)
        engine.Liquid=SymLiquid
        engine.Step=SymStep
        for seed in (3407,3408,3409):
            q=engine.HERE/"symmetry_runs"/f"plain_reflect4_fixed_{seed}"/"protocol.json"
            orig=SymSpec(**json.loads(q.read_text())["spec"])
            assert orig.cache_hash==sha and orig.fixed and orig.plain and not orig.repeat
            assert orig.driver_hash==digest(engine.HERE/"explore_symmetry.py")
            spec=replace(orig,repeat=True)
            key=f"plain_reflect4_fixed_repeat_{seed}"
            publish(active=key,status="training",epoch=0)
            result=engine.fit(gpu,OUT/key,spec,seed,policy.check_pause,publish)
            info["models"][key]=result["selected"]
        publish(status="completed",active=None)
    except BaseException as e:
        publish(status="failed",reason=repr(e))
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

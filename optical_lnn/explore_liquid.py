"""LNN-only CUDA search, fresh seeds, then matched history and clock ablations."""
from dataclasses import replace,asdict
import argparse
import msvcrt
import os
import time
import torch
from fit_liquid import fit, save, HERE
from liquid_optical import GPUData, Spec
from optical_data import Data,SOURCE,digest
import run_optical_queue as policy

OUT = HERE/"liquid_runs"
SPECS = dict(crop4=Spec(), cached4=Spec(local=False), crop12=Spec(length=12),
             wide4=Spec(width=96), memory12=Spec(length=12,memory=True))


def run():
    # Scope the local STOP to the new queue. Preserve the other queue's pause
    # and all global checks. No original research files are modified.
    policy.DEST=OUT
    clock=0.
    def poll():
        nonlocal clock
        now=time.monotonic()
        if now-clock>=1:
            policy.check_pause()
            clock=now
    info=dict(pid=os.getpid(),started=policy.utc(),status="loading",models={},
              test_opened=False,script_sha256=digest(__file__),
              candidates={k:asdict(s) for k,s in SPECS.items()})
    def publish(**kw):
        info.update(updated=policy.utc(),**kw)
        save(OUT/"status.json",info)
    publish()
    try:
        poll()
        torch.set_num_threads(2)
        assert torch.cuda.is_available()
        torch.set_float32_matmul_precision("highest")
        data=Data(SOURCE.resolve())
        save(OUT/"baseline.json",data.baseline())
        gpu=GPUData(data,SOURCE,poll)
        def experiment(name,spec,seed):
            key=f"{name}_{seed}"
            publish(status="training",active=key,epoch=0,best_epoch=None,best_deg=None,
                    last_deg=None,last_action=None,seconds=None)
            result=fit(gpu,OUT/key,spec,seed,poll,publish)
            info["models"][key]={k:result[k] for k in ("epochs","best_epoch")}
            val=result["selected"]
            info["models"][key].update({k:val[k] for k in ("all_deg","high_deg","legacy_deg","coverage")})
            publish()
            torch.cuda.empty_cache()
            return val["all_deg"]
        first={k:experiment(k,v,3407) for k,v in SPECS.items()}
        finalists=sorted(first,key=first.get)[:2]
        publish(finalists=finalists)
        means={}
        for name in finalists:
            paired=[experiment(name,SPECS[name],seed) for seed in (3408,3409)]
            means[name]=(sum(paired)+first[name])/3
        winner=min(means,key=means.get)
        publish(winner=winner,means=means)
        for seed in (3407,3408,3409):
            for k in ("repeat","fixed"):
                experiment(winner+"_"+k,replace(SPECS[winner],**{k:True}),seed)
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

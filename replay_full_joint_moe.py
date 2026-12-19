"""Full per-user VAL for continued shared control / sparse MoE with router cost."""
from pathlib import Path
from datetime import datetime,timezone
import os,argparse,importlib
from prepare_full_training import read,save
from joint_user_batches import JointPacketIF
from sparse_joint_moe import SparsePacketIF

R=Path(__file__).resolve().parent

def main(variant):
    selection=read(R/'experiments/full_joint_moe_pipeline/selection.json');backbone=selection['backbone']
    rp=importlib.import_module('replay_quality_context_warm' if backbone=='E' else 'replay_quality_context_gated')
    rp.hy.OUT=R/f'experiments/full_joint_moe_{variant}';rp.hy.PacketIF=SparsePacketIF if variant=='moe' else JointPacketIF
    rp.OUT=R/f'experiments/full_joint_moe_{variant}_replay'
    def status(stage,**kw):save(R/f'experiments/full_joint_moe_{variant}_replay_status.json',dict(
        utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,variant=variant,**kw))
    rp.status=status
    original=rp.replay
    def replay(*args,**kwargs):
        row=original(*args,**kwargs)
        # The inherited replay counts the two expert passes (6528 MAC) already.
        row['router_MAC']=row['outputs']*(848 if variant=='moe' else 0)
        row['counted_MAC']+=row['router_MAC']
        row['expert_dispatch']='top1 selected query rows only' if variant=='moe' else 'shared head'
        save(rp.OUT/f"user{row['user']}_eye{row['eye']}.json",row);return row
    rp.replay=replay;rp.main()
    p=rp.OUT/'complete.json';d=read(p)
    d['source']=f'Complete VAL, pooled-user {backbone} CNN/SNN warm start; {variant}; same learned C gate; rawN16/NaN/reset.'
    d['cost_scope']+=' Router MAC explicitly included for MoE; sparse dispatch overhead requires later live latency measurement.'
    save(p,d)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--variant',choices=['control','moe'],required=True);args=ap.parse_args()
    try:main(args.variant)
    except BaseException as ex:
        save(R/f'experiments/full_joint_moe_{args.variant}_replay_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage='failed',error=repr(ex)));raise

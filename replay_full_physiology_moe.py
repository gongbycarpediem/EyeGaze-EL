"""Full per-user learned-visibility replay; same support and fixed raw N16."""
from pathlib import Path
from datetime import datetime,timezone
import os,argparse
import replay_quality_context_warm as rp
from prepare_full_training import read,save
from joint_user_batches import JointPacketIF
from physiology_joint_moe import PhysiologyPacketIF
R=Path(__file__).resolve().parent

def main(variant):
    rp.hy.OUT=R/f'experiments/full_physiology_L_{variant}'
    rp.hy.PacketIF=PhysiologyPacketIF if variant=='motion' else JointPacketIF
    rp.OUT=R/f'experiments/full_physiology_L_{variant}_replay'
    def status(stage,**kw):save(R/f'experiments/full_physiology_L_{variant}_replay_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,variant=variant,**kw))
    rp.status=status;original=rp.replay
    def replay(*args,**kwargs):
        row=original(*args,**kwargs)
        row['router_MAC']=row['outputs']*(1824 if variant=='motion' else 0)
        row['counted_MAC']+=row['router_MAC']
        save(rp.OUT/f"user{row['user']}_eye{row['eye']}.json",row);return row
    rp.replay=replay;rp.main()
    p=rp.OUT/'complete.json';d=read(p)
    d['source']=f'Whole VAL all4users/8eyes; {variant} L matched1e-4 continuation; independent learned visibility, fixed rawN16; no teacher router input.'
    d['cost_scope']+=' Router linear MAC included; 3-channel event prefix and LayerNorm excluded from MAC, reflected in runtime.'
    save(p,d)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--variant',choices=['control','motion'],required=True);args=ap.parse_args()
    try:main(args.variant)
    except BaseException as ex:
        save(R/f'experiments/full_physiology_L_{args.variant}_replay_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage='failed',error=repr(ex)));raise

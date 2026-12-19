"""Complete per-user learned-gate VAL for the pooled K fixed-N16 SNN+CNN."""
from pathlib import Path
from datetime import datetime,timezone
import os
from prepare_sphere_aligned_cache import configured_hybrid
from joint_user_batches import JointPacketIF
from prepare_full_training import save
import replay_quality_context_warm as rp

R=Path(__file__).resolve().parent
def status(stage,**kw):
    save(R/'experiments/full_K_replay_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,**kw))

if __name__=='__main__':
    rp.hy=configured_hybrid();rp.hy.PacketIF=JointPacketIF
    rp.OUT=R/'experiments/full_quality_K_joint_users_replay';rp.status=status
    try:rp.main()
    except BaseException as ex:status('stopped' if isinstance(ex,KeyboardInterrupt) else 'failed',error=repr(ex));raise

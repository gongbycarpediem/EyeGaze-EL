"""Per-user full VAL evaluation of one jointly trained E or J shared model."""
from pathlib import Path
from datetime import datetime,timezone
import os,argparse,importlib
from prepare_full_training import save
from joint_user_batches import JointPacketIF

R=Path(__file__).resolve().parent
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--variant',choices=['E','J'],required=True);args=ap.parse_args()
    name='replay_quality_context_warm' if args.variant=='E' else 'replay_quality_context_gated'
    rp=importlib.import_module(name)
    rp.hy.OUT=R/f'experiments/full_real_hybrid_{args.variant}_joint_users'
    rp.hy.PacketIF=JointPacketIF
    rp.OUT=R/f'experiments/full_quality_{args.variant}_joint_users_replay'
    def status(stage,**kw):save(R/f'experiments/full_joint_users_{args.variant}_replay_status.json',dict(
        utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,**kw))
    rp.status=status
    try:rp.main()
    except BaseException as ex:
        status('stopped' if isinstance(ex,KeyboardInterrupt) else 'failed',error=repr(ex));raise

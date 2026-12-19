"""Re-encode every TRAIN/VAL raw-N16 packet using the new full CNN, no TEST."""
from pathlib import Path
from datetime import datetime,timezone
import os,hashlib,msvcrt
import train_full_hybrid_context_warm as hy
from prepare_full_training import read,save,stop
import torch,cv2
from sphere_batch_mapping import calibration_lookup

R=Path(__file__).resolve().parent

def status(stage,**kw):
    save(R/'experiments/full_K_cache_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,**kw))

def configured_hybrid():
    hy.A=R/'experiments/full_real_anchor_K_sphere_aligned'
    hy.OUT=R/'experiments/full_real_hybrid_K_joint_users'
    hy.CACHE=R/'data/full_hybrid_K_sphere_aligned'
    return hy

def main():
    h=configured_hybrid();h.OUT.mkdir(parents=True,exist_ok=True);h.CACHE.mkdir(parents=True,exist_ok=True)
    lock=(h.OUT/'cache.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    done=h.OUT/'cache_complete.json'
    if done.exists():return
    stop();assert (h.A/'complete.json').exists()
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.5);cv2.setNumThreads(1)
    report=read(R/'experiments/full_training_inventory.json');assert report['training_ready'] and report['completed_streams']==54
    sha=hashlib.sha256((h.A/'best.pt').read_bytes()).hexdigest()
    ck=torch.load(h.A/'best.pt',map_location='cpu',weights_only=False)
    cnn=h.Anchor().cuda().eval();cnn.load_state_dict(ck['model'])
    lookup=calibration_lookup();metas=[]
    for e in report['entries']:
        if not any(k in e['role_counts'] for k in ('train','validation')):continue
        stop();status('rebuilding_all_rawN16',user=e['user'],eye=e['eye'],completed_streams=len(metas))
        m=h.prepare_stream(cnn,e,ck,sha);old=lookup[(e['user'],e['eye'])]
        for k in ('packets','queries','windows','role'):assert m[k]==old[k],(k,m[k],old[k])
        m['sphere']=old['sphere'];m['sphere_support']=old['sphere_support'];metas.append(m)
    assert len(metas)==44
    assert sum(m['packets'] for m in metas if m['role']=='train')==26931524
    assert sum(m['queries'] for m in metas if m['role']=='train')==236047
    save(h.OUT/'cache_inventory.json',dict(anchor_sha256=sha,entries=metas,train_packets=26931524,test_opened=False))
    save(done,dict(streams=44,all_train_packets=26931524,all_train_queries=236047,anchor_sha256=sha,test_opened=False))
    status('complete',streams=44)

if __name__=='__main__':
    try:main()
    except BaseException as ex:status('stopped' if isinstance(ex,KeyboardInterrupt) else 'failed',error=repr(ex));raise

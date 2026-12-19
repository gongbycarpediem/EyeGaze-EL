"""Full pooled-user SNN training, one shared model/optimizer; E/J CNNs frozen."""
from pathlib import Path
from datetime import datetime,timezone
import os,sys,time,json,hashlib,argparse,msvcrt,importlib
import numpy as np
import torch
from train_full_anchor import next_schedule,checkpoint
from prepare_full_training import read,save,stop
from joint_user_batches import JointWindows,JointPacketIF,mixed_ray

R=Path(__file__).resolve().parent


def train(variant):
    hy=importlib.import_module('train_full_hybrid_context_warm' if variant=='E' else 'train_full_hybrid_context_gated')
    source=hy.OUT;out=R/f'experiments/full_real_hybrid_{variant}_joint_users'
    out.mkdir(parents=True,exist_ok=True)
    def status(stage,**kw):save(R/f'experiments/full_joint_users_{variant}_status.json',dict(
        utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,variant=variant,**kw))
    lock=(out/'train.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    if (out/'complete.json').exists():return
    stop();torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.5)
    torch.manual_seed(3407);torch.cuda.manual_seed_all(3407)
    inv=read(source/'cache_inventory.json');metas=inv['entries']
    assert len(metas)==44 and hashlib.sha256((hy.A/'best.pt').read_bytes()).hexdigest()==inv['anchor_sha256']
    tr=[hy.Stream(m) for m in metas if m['role']=='train'];va=[hy.Stream(m) for m in metas if m['role']=='validation']
    assert sorted({s.meta['user'] for s in tr})==[1,*range(4,21)]
    assert sorted({s.meta['user'] for s in va})==[2,21,22,23]
    status('loading_global_TRAIN_pool',train_users=18,train_streams=len(tr))
    pool=JointWindows(tr)
    assert pool.total_packets==26931524 and pool.total_queries==236047
    save(out/'cache_inventory.json',inv)
    model=JointPacketIF().cuda();opt=torch.optim.Adam(model.parameters(),lr=.001)
    rng=np.random.default_rng(3407);batch=64;history=[];epoch=bad=halves=0;best=float('inf');lr=.001;wall=0.
    threshold=float(np.percentile(np.concatenate([s.d['motion_proxy_deg_s'] for s in tr]),75))
    if (out/'last.pt').exists():
        ck=torch.load(out/'last.pt',map_location='cuda',weights_only=False)
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        epoch,bad,halves,best,lr,wall=(ck[k] for k in ('epoch','bad','halves','best','lr','wall'))
        history=ck['history'];rng.bit_generator.state=ck['rng']
    protocol=dict(variant=variant,training='One shared SNN and Adam optimizer; all 18 TRAIN users pooled before global window shuffle, mixed users inside optimizer batches; not sequential user training.',
        train_users=[1,*range(4,21)],validation_users=[2,21,22,23],train_streams=len(tr),
        full_train_packets_per_epoch=pool.total_packets,train_queries=pool.total_queries,windows=len(pool.windows),batch_windows=batch,
        frame_and_event_rule='CNN already trained from global all-user image shuffle; raw N16 window internals chronological, each window state isolated; per-query CAL remains attached.',
        epoch_cap=None,patience=5,halvings=5,continue_after_fifth=True,restore='Best shared model and Adam state, cumulative current LR',
        initialization='Fresh seed3407 SNN, no sequential-user checkpoint resume',seed=3407,sample_caps=None,
        accumulator='FP64 prefix of FP32 currents; prevents mixed-batch unrelated windows shifting IF threshold through FP32 cancellation; same architecture and FP32 parameters',
        CNN_checkpoint=str(hy.A/'best.pt'),CNN_sha256=inv['anchor_sha256'],cache_inventory=str(source/'cache_inventory.json'),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),batch_source_sha256=hashlib.sha256((R/'joint_user_batches.py').read_bytes()).hexdigest(),
        evaluation='One frozen shared model, per-user statistics aggregated as subject macro; no test reopening',test_opened=False)
    save(out/'protocol.json',protocol)
    def state():return dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,bad=bad,halves=halves,
                            best=best,lr=lr,wall=wall,history=history,rng=rng.bit_generator.state,training_protocol='global_mixed_users_v1')
    while True:
        stop();epoch+=1;model.train();started=time.perf_counter();processed=seen=0;loss_sum=0.
        order=pool.order(rng);mix=pool.describe_order(order,batch)
        for step,a in enumerate(range(0,len(order),batch)):
            stop();ids=order[a:a+batch];b=pool.batch(ids);opt.zero_grad(set_to_none=True)
            delta,_=model.endpoint(b['packets'],b['starts'],b['ends'],b['context'],b['age'])
            pred=mixed_ray(b['center']+delta,b)
            loss=25*(pred-b['target']).square().sum(1).mean()+1e-5*delta.square().mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite joint-user loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
            processed+=len(b['packets']);seen+=len(delta);loss_sum+=float(loss.detach())*len(delta)
            if step%100==0:status('training_global_mixed_users',epoch=epoch,step=step,steps=mix['batches'],
                                 packets_seen=processed,expected_packets=pool.total_packets,
                                 batch_users=sorted(np.unique(pool.users[ids]).tolist()),lr=lr,halves=halves)
        assert processed==pool.total_packets and seen==pool.total_queries
        val=hy.evaluate(model,va,batch,threshold);torch.cuda.synchronize();seconds=time.perf_counter()-started;wall+=seconds
        best,bad,halves,lr,action=next_schedule(best,val['subject_macro_deg'],bad,halves,lr)
        history.append(dict(epoch=epoch,validation=val,loss=loss_sum/seen,best_deg=best,lr_next=lr,halves=halves,
                            action=action,seconds=seconds,packets_seen=processed,queries_seen=seen,global_mixing=mix))
        if action=='improved':checkpoint(out/'best.pt',state())
        if action=='rollback_best_and_halve':
            ck=torch.load(out/'best.pt',map_location='cuda',weights_only=False)
            model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
            for g in opt.param_groups:g['lr']=lr
        checkpoint(out/'last.pt',state());save(out/'history.json',history)
        status('converged' if action=='converged' else 'epoch_complete',epoch=epoch,best_deg=best,lr=lr,halves=halves,global_mixing=mix)
        print(json.dumps(dict(variant=variant,epoch=epoch,validation_deg=val['subject_macro_deg'],best=best,
                             action=action,seconds=seconds,packets=processed,queries=seen,mean_users_per_batch=mix['mean_users_per_batch'])),flush=True)
        if action=='converged':
            save(out/'complete.json',dict(epochs=epoch,best_deg=best,seconds=wall,whole_recordings=True,
                 train_packets_per_epoch=processed,train_queries_per_epoch=seen,training_protocol='global_mixed_users_v1',
                 shared_model=True,shared_optimizer=True,test_opened=False));return


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--variant',choices=['E','J'],required=True);args=ap.parse_args()
    try:train(args.variant)
    except BaseException as ex:
        save(R/f'experiments/full_joint_users_{args.variant}_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),
             pid=os.getpid(),stage='stopped' if isinstance(ex,KeyboardInterrupt) else 'failed',error=repr(ex)))
        raise

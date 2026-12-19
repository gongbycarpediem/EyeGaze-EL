"""Paired full pooled-user continuation control versus sparse MoE capacity."""
from pathlib import Path
from datetime import datetime,timezone
import os,time,argparse,msvcrt,importlib,hashlib
import numpy as np
import torch
from train_full_anchor import next_schedule,checkpoint
from prepare_full_training import read,save,stop
from joint_user_batches import JointWindows,JointPacketIF,mixed_ray
from sparse_joint_moe import SparsePacketIF

R=Path(__file__).resolve().parent


def train(variant):
    selection=read(R/'experiments/full_joint_moe_pipeline/selection.json');backbone=selection['backbone']
    hy=importlib.import_module('train_full_hybrid_context_warm' if backbone=='E' else 'train_full_hybrid_context_gated')
    source=R/f'experiments/full_real_hybrid_{backbone}_joint_users'
    out=R/f'experiments/full_joint_moe_{variant}';out.mkdir(parents=True,exist_ok=True)
    def status(stage,**kw):save(R/f'experiments/full_joint_moe_{variant}_status.json',dict(
        utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,variant=variant,backbone=backbone,**kw))
    lock=(out/'train.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    if (out/'complete.json').exists():return
    stop();torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.5)
    torch.manual_seed(3407);torch.cuda.manual_seed_all(3407)
    inv=read(source/'cache_inventory.json');assert inv['anchor_sha256']==hashlib.sha256((hy.A/'best.pt').read_bytes()).hexdigest()
    assert len(inv['entries'])==44
    tr=[hy.Stream(m) for m in inv['entries'] if m['role']=='train'];va=[hy.Stream(m) for m in inv['entries'] if m['role']=='validation']
    status('loading_full_global_TRAIN_pool');pool=JointWindows(tr)
    assert sorted(set(pool.users.tolist()))==[1,*range(4,21)] and pool.total_packets==26931524 and pool.total_queries==236047
    save(out/'cache_inventory.json',inv)
    model=(SparsePacketIF() if variant=='moe' else JointPacketIF()).cuda()
    ck=torch.load(source/'best.pt',map_location='cuda',weights_only=False)
    if variant=='moe':model.warm_start(ck['model'])
    else:model.load_state_dict(ck['model'])
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    rng=np.random.default_rng(3407);batch=64;history=[];epoch=bad=halves=0;best=float('inf');lr=.001;wall=0.
    threshold=float(np.percentile(np.concatenate([s.d['motion_proxy_deg_s'] for s in tr]),75))
    def state():return dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,bad=bad,halves=halves,
        best=best,lr=lr,wall=wall,history=history,rng=rng.bit_generator.state,variant=variant,backbone=backbone)
    if (out/'last.pt').exists():
        ck=torch.load(out/'last.pt',map_location='cuda',weights_only=False)
        assert ck['variant']==variant and ck['backbone']==backbone
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        epoch,bad,halves,best,lr,wall=(ck[k] for k in ('epoch','bad','halves','best','lr','wall'))
        history=ck['history'];rng.bit_generator.state=ck['rng']
    else:
        initial=hy.evaluate(model,va,batch,threshold);best=initial['subject_macro_deg']
        save(out/'initial_validation.json',initial);checkpoint(out/'best.pt',state());checkpoint(out/'last.pt',state())
    save(out/'protocol.json',dict(variant=variant,backbone=backbone,source_checkpoint=str(source/'best.pt'),
        source_checkpoint_sha256=hashlib.sha256((source/'best.pt').read_bytes()).hexdigest(),
        training='All18 TRAIN users globally mixed in each optimizer batch, one shared model/optimizer. Full windows once per epoch.',
        train_users=[1,*range(4,21)],packets_per_epoch=26931524,queries_per_epoch=236047,windows=len(pool.windows),
        paired_control='Both variants start the same converged SNN, fresh Adam .001 and identical global shuffle seed3407; epoch0 retained as best candidate.',
        experts='Four latent residual experts, top1 dispatch. No physiological class labels claimed; independent unchanged visibility gate.',
        balance_loss_weight=.001 if variant=='moe' else 0.,budget=model.budget() if variant=='moe' else dict(total_SNN_parameters=3842,SNN_query_MAC=6528,current_MAC_per_N16_packet=512),
        patience=5,halvings=5,rollback_model_optimizer=True,continue_after_fifth=True,epoch_cap=None,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        model_source_sha256=hashlib.sha256((R/'sparse_joint_moe.py').read_bytes()).hexdigest(),test_opened=False))
    while True:
        stop();epoch+=1;model.train();started=time.perf_counter();processed=seen=0;loss_sum=0.;route_counts=np.zeros(4,np.int64)
        order=pool.order(rng);mix=pool.describe_order(order,batch)
        for step,a in enumerate(range(0,len(order),batch)):
            stop();b=pool.batch(order[a:a+batch]);opt.zero_grad(set_to_none=True)
            delta,_=model.endpoint(b['packets'],b['starts'],b['ends'],b['context'],b['age'])
            pred=mixed_ray(b['center']+delta,b)
            loss=25*(pred-b['target']).square().sum(1).mean()+1e-5*delta.square().mean()
            if variant=='moe':
                loss=loss+.001*model.balance_loss;route_counts+=model.route_counts.cpu().numpy()
            if not torch.isfinite(loss):raise ValueError('Nonfinite MoE paired loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
            processed+=len(b['packets']);seen+=len(delta);loss_sum+=float(loss.detach())*len(delta)
            if step%100==0:status('training_full_global_mixed_users',epoch=epoch,step=step,steps=mix['batches'],
                packets_seen=processed,queries_seen=seen,lr=lr,halves=halves)
        assert processed==pool.total_packets and seen==pool.total_queries
        val=hy.evaluate(model,va,batch,threshold);torch.cuda.synchronize();seconds=time.perf_counter()-started;wall+=seconds
        best,bad,halves,lr,action=next_schedule(best,val['subject_macro_deg'],bad,halves,lr)
        history.append(dict(epoch=epoch,validation=val,loss=loss_sum/seen,best_deg=best,lr_next=lr,halves=halves,
            action=action,seconds=seconds,packets_seen=processed,queries_seen=seen,global_mixing=mix,route_counts=route_counts.tolist()))
        if action=='improved':checkpoint(out/'best.pt',state())
        if action=='rollback_best_and_halve':
            ck=torch.load(out/'best.pt',map_location='cuda',weights_only=False)
            model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
            for g in opt.param_groups:g['lr']=lr
        checkpoint(out/'last.pt',state());save(out/'history.json',history)
        status('converged' if action=='converged' else 'epoch_complete',epoch=epoch,best_deg=best,lr=lr,halves=halves)
        print(dict(variant=variant,epoch=epoch,best_deg=best,action=action,seconds=seconds),flush=True)
        if action=='converged':
            save(out/'complete.json',dict(epochs=epoch,best_deg=best,seconds=wall,whole_recordings=True,
                train_packets_per_epoch=processed,train_queries_per_epoch=seen,variant=variant,backbone=backbone,test_opened=False));return


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--variant',choices=['control','moe'],required=True);args=ap.parse_args()
    try:train(args.variant)
    except BaseException as ex:
        save(R/f'experiments/full_joint_moe_{args.variant}_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage='stopped' if isinstance(ex,KeyboardInterrupt) else 'failed',error=repr(ex)));raise

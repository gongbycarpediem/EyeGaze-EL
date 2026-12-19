"""Complete pooled 18-user E continuation vs motion-supervised sparse experts."""
from pathlib import Path
from datetime import datetime,timezone
import os,time,argparse,msvcrt,hashlib
import numpy as np
import torch
import train_full_hybrid_context_warm as hy
from train_full_anchor import next_schedule,checkpoint
from prepare_full_training import read,save,stop
from joint_user_batches import JointWindows,JointPacketIF,mixed_ray
from physiology_joint_moe import PhysiologyPacketIF,route_loss

R=Path(__file__).resolve().parent
BATCH=256
LR=1e-4

def train(variant):
    out=R/f'experiments/full_physiology_L_{variant}';out.mkdir(parents=True,exist_ok=True)
    def status(stage,**kw):save(R/f'experiments/full_physiology_L_{variant}_status.json',dict(
        utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,variant=variant,**kw))
    lock=(out/'train.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    if (out/'complete.json').exists():return
    stop();torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.5)
    torch.manual_seed(3407);torch.cuda.manual_seed_all(3407)
    source=R/'experiments/full_real_hybrid_E_joint_users';inv=read(source/'cache_inventory.json')
    assert inv['anchor_sha256']==hashlib.sha256((hy.A/'best.pt').read_bytes()).hexdigest()
    tr=[hy.Stream(m) for m in inv['entries'] if m['role']=='train'];va=[hy.Stream(m) for m in inv['entries'] if m['role']=='validation']
    status('loading_full_global_TRAIN_pool',users=18)
    pool=JointWindows(tr);assert pool.total_packets==26931524 and pool.total_queries==236047
    assert sorted(set(pool.users.tolist()))==[1,*range(4,21)] and len(tr)==36 and len(va)==8
    sup=read(R/'data/full_physiology_L/complete.json');labels=[]
    for s in tr:
        with np.load(R/f"data/full_physiology_L/user{s.meta['user']}_eye{s.meta['eye']}.npz") as z:
            assert np.array_equal(z['frame'],s.d['frame']) and np.array_equal(z['window_id'],s.d['window_id'])
            labels.append(z['motion_soft'])
    pool.data['motion_soft']=torch.from_numpy(np.concatenate(labels)).cuda()
    class_weight=torch.tensor(sup['class_weight'],device='cuda')
    save(out/'cache_inventory.json',inv)
    model=(PhysiologyPacketIF() if variant=='motion' else JointPacketIF()).cuda()
    base=torch.load(source/'best.pt',map_location='cuda',weights_only=False)
    if variant=='motion':model.warm_start(base['model'])
    else:model.load_state_dict(base['model'])
    protocol=dict(variant=variant,backbone='E',train_users=[1,*range(4,21)],validation_users=[2,21,22,23],
        all_users_one_model_optimizer=True,train_packets_per_epoch=pool.total_packets,train_queries_per_epoch=pool.total_queries,
        windows=len(pool.windows),batch_windows=BATCH,initial_lr=LR,seed=3407,
        experts='stable/slow/fast soft motion proxies, top1 selected rows only; visibility remains independent',
        supervision=sup,router_warmup_full_epochs=2 if variant=='motion' else 0,router_warmup_lr=.001,
        supervised_route_loss_weight=.02 if variant=='motion' else 0.,uniform_balance_loss=False,
        router_gradient_to_SNN=False,paired_control='Same E warm weights, fresh Adam 1e-4, 256-window full global shuffle and seed; motion alone has router warmup and soft supervision.',
        budget=model.budget() if variant=='motion' else dict(total_SNN_parameters=3842,SNN_query_MAC=6528,current_MAC_per_N16_packet=512),
        CNN_checkpoint=str(hy.A/'best.pt'),source_checkpoint=str(source/'best.pt'),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        model_source_sha256=hashlib.sha256((R/'physiology_joint_moe.py').read_bytes()).hexdigest(),
        patience=5,halvings=5,rollback_model_optimizer=True,continue_after_fifth=True,epoch_cap=None,test_opened=False)
    save(out/'protocol.json',protocol)
    warm_seconds=0.
    if variant=='motion' and not (out/'last.pt').exists():
        warm_path=out/'router_warm.pt';warm_history=[];warm_epoch=0;wrng=np.random.default_rng(9271)
        for p in model.parameters():p.requires_grad_(False)
        for p in model.router.parameters():p.requires_grad_(True)
        wopt=torch.optim.Adam(model.router.parameters(),lr=.001)
        if warm_path.exists():
            wck=torch.load(warm_path,map_location='cuda',weights_only=False);model.load_state_dict(wck['model']);wopt.load_state_dict(wck['optimizer'])
            warm_epoch=wck['epoch'];warm_history=wck['history'];warm_seconds=wck['seconds'];wrng.bit_generator.state=wck['rng']
        while warm_epoch<2:
            stop();started=time.perf_counter();model.train();order=pool.order(wrng);seen=processed=0;loss_sum=0.;routes=np.zeros(3,np.int64)
            for step,a in enumerate(range(0,len(order),BATCH)):
                stop();b=pool.batch(order[a:a+BATCH]);wopt.zero_grad(set_to_none=True)
                model.endpoint(b['packets'],b['starts'],b['ends'],b['context'],b['age'])
                loss=route_loss(model.motion_logits,b['motion_soft'],class_weight)
                loss.backward();wopt.step();seen+=len(b['age']);processed+=len(b['packets']);loss_sum+=float(loss.detach())*len(b['age'])
                routes+=model.route_counts.cpu().numpy()
                if step%25==0:status('router_warmup_all_TRAIN',warm_epoch=warm_epoch+1,step=step,steps=235,queries_seen=seen,packets_seen=processed)
            assert seen==pool.total_queries and processed==pool.total_packets
            torch.cuda.synchronize();warm_seconds+=time.perf_counter()-started;warm_epoch+=1
            warm_history.append(dict(epoch=warm_epoch,loss=loss_sum/seen,route_counts=routes.tolist(),packets=processed,queries=seen))
            checkpoint(warm_path,dict(model=model.state_dict(),optimizer=wopt.state_dict(),epoch=warm_epoch,history=warm_history,rng=wrng.bit_generator.state,seconds=warm_seconds))
            save(out/'router_warmup_history.json',warm_history)
        for p in model.parameters():p.requires_grad_(True)
    opt=torch.optim.Adam(model.parameters(),lr=LR)
    rng=np.random.default_rng(3407);history=[];epoch=bad=halves=0;best=float('inf');lr=LR;wall=0.
    threshold=float(np.percentile(np.concatenate([s.d['motion_proxy_deg_s'] for s in tr]),75))
    def state():return dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,bad=bad,halves=halves,best=best,lr=lr,
        wall=wall,history=history,rng=rng.bit_generator.state,variant=variant,warm_seconds=warm_seconds,
        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
    if (out/'last.pt').exists():
        ck=torch.load(out/'last.pt',map_location='cuda',weights_only=False);assert ck['variant']==variant
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        epoch,bad,halves,best,lr,wall=(ck[k] for k in ('epoch','bad','halves','best','lr','wall'))
        history=ck['history'];rng.bit_generator.state=ck['rng'];warm_seconds=ck['warm_seconds']
        torch.set_rng_state(ck['torch_rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu())
    else:
        initial=hy.evaluate(model,va,BATCH,threshold);best=initial['subject_macro_deg']
        save(out/'initial_validation.json',initial);checkpoint(out/'best.pt',state());checkpoint(out/'last.pt',state())
    while True:
        stop();epoch+=1;model.train();started=time.perf_counter();processed=seen=0;loss_sum=route_sum=0.;routes=np.zeros(3,np.int64);conf=np.zeros((3,3),np.int64)
        order=pool.order(rng);mix=pool.describe_order(order,BATCH)
        for step,a in enumerate(range(0,len(order),BATCH)):
            stop();b=pool.batch(order[a:a+BATCH]);opt.zero_grad(set_to_none=True)
            delta,_=model.endpoint(b['packets'],b['starts'],b['ends'],b['context'],b['age'])
            pred=mixed_ray(b['center']+delta,b)
            loss=25*(pred-b['target']).square().sum(1).mean()+1e-5*delta.square().mean()
            if variant=='motion':
                ce=route_loss(model.motion_logits,b['motion_soft'],class_weight);loss=loss+.02*ce
                routes+=model.route_counts.cpu().numpy();route_sum+=float(ce.detach())*len(delta)
                index=b['motion_soft'].argmax(1)*3+model.motion_logits.argmax(1)
                conf+=torch.bincount(index,minlength=9).reshape(3,3).cpu().numpy()
            if not torch.isfinite(loss):raise ValueError('Nonfinite full physiology training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
            processed+=len(b['packets']);seen+=len(delta);loss_sum+=float(loss.detach())*len(delta)
            if step%25==0:status('training_full_global_mixed_users',epoch=epoch,step=step,steps=mix['batches'],packets_seen=processed,queries_seen=seen,lr=lr,halves=halves)
        assert processed==pool.total_packets and seen==pool.total_queries
        val=hy.evaluate(model,va,BATCH,threshold);torch.cuda.synchronize();seconds=time.perf_counter()-started;wall+=seconds
        best,bad,halves,lr,action=next_schedule(best,val['subject_macro_deg'],bad,halves,lr)
        history.append(dict(epoch=epoch,validation=val,loss=loss_sum/seen,route_loss=route_sum/seen,best_deg=best,lr_next=lr,halves=halves,
            action=action,seconds=seconds,packets_seen=processed,queries_seen=seen,global_mixing=mix,route_counts=routes.tolist(),motion_proxy_confusion=conf.tolist()))
        if action=='improved':checkpoint(out/'best.pt',state())
        if action=='rollback_best_and_halve':
            ck=torch.load(out/'best.pt',map_location='cuda',weights_only=False);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
            for g in opt.param_groups:g['lr']=lr
        checkpoint(out/'last.pt',state());save(out/'history.json',history)
        status('converged' if action=='converged' else 'epoch_complete',epoch=epoch,best_deg=best,lr=lr,halves=halves,seconds=wall)
        print(dict(variant=variant,epoch=epoch,validation_deg=val['subject_macro_deg'],best_deg=best,action=action,seconds=seconds,routes=routes.tolist()),flush=True)
        if action=='converged':
            save(out/'complete.json',dict(epochs=epoch,best_deg=best,seconds=wall,router_warmup_seconds=warm_seconds,whole_recordings=True,
                train_packets_per_epoch=processed,train_queries_per_epoch=seen,variant=variant,test_opened=False));return

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--variant',choices=['control','motion'],required=True);args=ap.parse_args()
    try:train(args.variant)
    except BaseException as ex:
        save(R/f'experiments/full_physiology_L_{args.variant}_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage='stopped' if isinstance(ex,KeyboardInterrupt) else 'failed',error=repr(ex)));raise

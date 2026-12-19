"""Full18user pooled cached-CNN visibility training, static vs causal temporal."""
from pathlib import Path
from datetime import datetime,timezone
import os,time,argparse,msvcrt
import numpy as np
import torch
from torch.nn import functional as F
from train_full_anchor import next_schedule,checkpoint
from prepare_full_training import read,save,stop
from temporal_visibility import VisibilityHead,batch_inputs

R=Path(__file__).resolve().parent;CACHE=R/'data/full_visibility_M'

def load_data():
    features=np.load(CACHE/'features.npy',mmap_mode='r')
    d={'features':torch.from_numpy(np.array(features)).cuda()}
    with np.load(CACHE/'index.npz') as z:
        for k in z.files:
            value=z[k]
            if k in ['prev1','prev2','label','user','eye','frame']:value=value.astype(np.int64)
            d[k]=torch.from_numpy(value).cuda()
    tr=torch.where(~d['validation'])[0];va=torch.where(d['validation'])[0]
    assert len(tr)==261663 and len(va)==41969
    return d,tr,va

@torch.inference_mode()
def evaluate(model,d,va,batch):
    model.eval();conf={};area_error=trend_error=0.;na=nt=0
    for ids in va.split(batch):
        stop();logits,ratio,trend=model(*batch_inputs(d,ids));pred=logits.argmax(1);true=d['label'][ids]
        for user in d['user'][ids].unique().tolist():
            mask=d['user'][ids]==user;c=torch.bincount(true[mask]*3+pred[mask],minlength=9).reshape(3,3)
            conf[user]=conf.get(user,torch.zeros_like(c))+c
        known=torch.isfinite(d['area'][ids]);area_error+=float((ratio[known]-d['area'][ids][known]).abs().sum());na+=int(known.sum())
        known=d['trend_valid'][ids];trend_error+=float((trend[known]-d['trend'][ids][known]).abs().sum());nt+=int(known.sum())
    rows=[]
    for u,c in sorted(conf.items()):
        cm=c.cpu().numpy();support=cm.sum(1);recall=np.diag(cm)/np.maximum(support,1)
        rows.append(dict(user=u,confusion=cm.tolist(),recall=recall.tolist(),balanced_error=float(1-recall[support>0].mean()),
            invalid_false_valid=float(cm[1:,0].sum()/max(support[1:].sum(),1)),valid_rejected=float(cm[0,1:].sum()/max(support[0],1))))
    return dict(subject_macro_balanced_error=float(np.mean([v['balanced_error'] for v in rows])),per_user=rows,area_mae=area_error/max(na,1),trend_mae=trend_error/max(nt,1),test_opened=False)

def train(variant):
    out=R/f'experiments/full_visibility_M_{variant}';out.mkdir(parents=True,exist_ok=True)
    lock=(out/'train.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    if (out/'complete.json').exists():return
    def status(stage,**kw):save(R/f'experiments/full_visibility_M_{variant}_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,variant=variant,**kw))
    stop();torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.4);torch.manual_seed(3407);torch.cuda.manual_seed_all(3407)
    d,tr,va=load_data();meta=read(CACHE/'complete.json');ck=torch.load(meta['source_C_checkpoint'],map_location='cpu',weights_only=False)
    model=VisibilityHead(variant=='temporal').cuda();model.warm_start(ck['model'])
    opt=torch.optim.Adam(model.parameters(),lr=.001);gen=torch.Generator().manual_seed(3407)
    counts=torch.bincount(d['label'][tr],minlength=3);weights=(counts.sum()/counts.clamp_min(1)).float().sqrt();weights/=weights.mean()
    epoch=bad=halves=0;best=float('inf');lr=.001;history=[];wall=0.;batch=4096
    def state():return dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,bad=bad,halves=halves,best=best,lr=lr,wall=wall,history=history,rng=gen.get_state(),variant=variant)
    if (out/'last.pt').exists():
        ck=torch.load(out/'last.pt',map_location='cuda',weights_only=False);assert ck['variant']==variant
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);epoch,bad,halves,best,lr,wall=(ck[k] for k in ('epoch','bad','halves','best','lr','wall'));history=ck['history'];gen.set_state(ck['rng'].cpu())
    else:
        initial=evaluate(model,d,va,batch);best=initial['subject_macro_balanced_error'];save(out/'initial_validation.json',initial);checkpoint(out/'best.pt',state());checkpoint(out/'last.pt',state())
    save(out/'protocol.json',dict(variant=variant,full_TRAIN_frames=len(tr),full_VAL_readable_frames=len(va),train_users=[1,*range(4,21)],validation_users=[2,21,22,23],
        model='C frozen shared whole-eye/local CNN encoder + trained C base head + LayerNorm206/32/5 residual temporal head',
        ablation='Static uses zero feature differences/time; same parameter count, optimizer, shuffle, loss. Temporal uses previous2 features with measured gaps.',
        cached_features_are_all_frames=True,encoder_frozen=True,loss='weightedCE + .2areaSmoothL1 + .05knownAreaChangeSmoothL1',
        reject_policy='predicted blink or unknown -> NaN; reset gaze events then wait freshN16. Visibility history retained during occlusion.',
        selection='equal-user balanced class error; full hybrid angle/coverage/false-valid/recovery replay after convergence',
        epoch_cap=None,patience=5,halvings=5,rollback_best_model_optimizer=True,continue_after_fifth=True,
        linear_extra_MAC_per_frame=206*32+32*5,visibility_history_bytes_per_eye=544,test_opened=False))
    while True:
        stop();epoch+=1;model.train();start=time.perf_counter();seen=0;loss_sum=0.
        order=tr[torch.randperm(len(tr),generator=gen).cuda()]
        for ids in order.split(batch):
            stop();logits,ratio,trend=model(*batch_inputs(d,ids));opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(logits,d['label'][ids],weight=weights);known=torch.isfinite(d['area'][ids])
            if known.any():loss=loss+.2*F.smooth_l1_loss(ratio[known],d['area'][ids][known])
            known=d['trend_valid'][ids]
            if known.any():loss=loss+.05*F.smooth_l1_loss(trend[known],d['trend'][ids][known])
            if not torch.isfinite(loss):raise ValueError('Nonfinite visibility loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();seen+=len(ids);loss_sum+=float(loss.detach())*len(ids)
        assert seen==261663
        val=evaluate(model,d,va,batch);torch.cuda.synchronize();seconds=time.perf_counter()-start;wall+=seconds
        best,bad,halves,lr,action=next_schedule(best,val['subject_macro_balanced_error'],bad,halves,lr)
        history.append(dict(epoch=epoch,validation=val,train_loss=loss_sum/seen,frames_seen=seen,best=best,lr_next=lr,halves=halves,action=action,seconds=seconds))
        if action=='improved':checkpoint(out/'best.pt',state())
        if action=='rollback_best_and_halve':
            ck=torch.load(out/'best.pt',map_location='cuda',weights_only=False);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
            for group in opt.param_groups:group['lr']=lr
        checkpoint(out/'last.pt',state());save(out/'history.json',history);status('converged' if action=='converged' else 'epoch_complete',epoch=epoch,best_balanced_error=best,halves=halves,seconds=wall)
        print(dict(variant=variant,epoch=epoch,balanced_error=val['subject_macro_balanced_error'],best=best,action=action,frames=seen,seconds=seconds),flush=True)
        if action=='converged':break
    ck=torch.load(out/'best.pt',map_location='cuda',weights_only=False);model.load_state_dict(ck['model']);model.eval();pred=np.full(len(d['features']),2,np.int64)
    with torch.inference_mode():
        for ids in va.split(batch):
            logits,_,_=model(*batch_inputs(d,ids));pred[ids.cpu().numpy()]=logits.argmax(1).cpu().numpy()
    dest=out/'predictions';dest.mkdir(exist_ok=True)
    for e in meta['entries']:
        if e['role']!='validation':continue
        a,b=e['start'],e['end'];np.savez_compressed(dest/f"user{e['user']}_eye{e['eye']}.npz",frame=d['frame'][a:b].cpu().numpy(),quality=pred[a:b])
    save(out/'complete.json',dict(epochs=epoch,best_balanced_error=best,seconds=wall,full_TRAIN_frames=261663,full_VAL_readable_frames=41969,encoder_frozen=True,test_opened=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--variant',choices=['static','temporal'],required=True);args=ap.parse_args()
    try:train(args.variant)
    except BaseException as ex:
        save(R/f'experiments/full_visibility_M_{args.variant}_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage='stopped' if isinstance(ex,KeyboardInterrupt) else 'failed',error=repr(ex)));raise

"""Whole-EBV inexpensive global eye-quality gate, independent of pupil attention.
Train all TRAIN frames, validate all VAL excluding CAL/guards. Targets are the
frozen area-based pseudo-quality classes, not human-confirmed blink labels.
"""
from pathlib import Path
from datetime import datetime,timezone
import sys,os,time,json,msvcrt
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R))
from train_full_anchor import next_schedule,checkpoint
from prepare_full_training import read,save,stop
import numpy as np,torch,cv2
from torch import nn
from torch.nn import functional as F
OUT=R/'experiments/full_quality_gate_B'

class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(1,8,3,2,1),nn.SiLU(),nn.Conv2d(8,16,3,2,1),nn.SiLU(),nn.Conv2d(16,16,3,2,1),nn.SiLU())
        self.head=nn.Linear(34,4)
    def forward(self,x):
        mean=x.mean((2,3));std=x.std((2,3),unbiased=False).clamp_min(1/255)
        z=self.net(((x-mean[:,:,None,None])/std[:,:,None,None]).clamp(-5,5))
        features=torch.cat([z.mean((2,3)),z.amax((2,3)),mean,std],1)
        o=self.head(features);return o[:,:3],o[:,3].sigmoid()


def status(stage,**kw):
    save(R/'experiments/full_quality_gate_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,**kw))


def load_all():
    report=read(R/'experiments/full_training_inventory.json');assert report['training_ready']
    count=sum(sum(e['role_counts'].get(k,{}).get('frames',0) for k in ('train','validation')) for e in report['entries'])
    images=torch.empty((count,1,32,48),dtype=torch.uint8,device='cuda');labels=[];areas=[];users=[];roles=[];cursor=0
    for e in report['entries']:
        if not any(k in e['role_counts'] for k in ('train','validation')):continue
        with np.load(e['index'],allow_pickle=False) as z:d=dict(z)
        sel=np.flatnonzero(np.isin(d['subject_role'],['train','validation'])&d.get('source_readable',np.ones(len(d['index']),bool)))
        native=np.load(e['native_images'],mmap_mode='r',allow_pickle=False)
        for a in range(0,len(sel),512):
            stop();ii=sel[a:a+512];x=np.stack([cv2.resize(native[i],(48,32),interpolation=cv2.INTER_AREA) for i in ii])
            images[cursor+a:cursor+a+len(ii),0]=torch.from_numpy(x).cuda()
        labels.append(d['quality_label'][sel]);areas.append(d['area_ratio'][sel]);users.append(np.full(len(sel),e['user']));roles.append((d['subject_role'][sel]=='validation'))
        cursor+=len(sel);status('loading_full_images',loaded=cursor,all_frames=count,user=e['user'],eye=e['eye'])
    data=dict(images=images[:cursor],label=torch.tensor(np.concatenate(labels),dtype=torch.long,device='cuda'),area=torch.tensor(np.concatenate(areas),dtype=torch.float32,device='cuda'),user=torch.tensor(np.concatenate(users),device='cuda'))
    role=torch.tensor(np.concatenate(roles),device='cuda');tr=torch.where(~role)[0];va=torch.where(role)[0]
    return data,tr,va


@torch.inference_mode()
def evaluate(model,d,va,batch):
    model.eval();conf={};area_sum=area_count=0
    for ids in va.split(batch):
        stop();logits,ratio=model(d['images'][ids].float()/255);pred=logits.argmax(1);true=d['label'][ids]
        for u in d['user'][ids].unique().tolist():
            mask=d['user'][ids]==u;c=torch.bincount(true[mask]*3+pred[mask],minlength=9).reshape(3,3)
            conf[u]=conf.get(u,torch.zeros_like(c))+c
        known=torch.isfinite(d['area'][ids]);area_sum+=float((ratio[known]-d['area'][ids][known]).abs().sum());area_count+=int(known.sum())
    rows=[]
    for u,c in sorted(conf.items()):
        cm=c.cpu().numpy();support=cm.sum(1);recall=np.diag(cm)/np.maximum(support,1);present=support>0
        rows.append(dict(user=u,confusion=cm.tolist(),recall=recall.tolist(),balanced_error=float(1-recall[present].mean()),
          invalid_false_valid=float(cm[1:,0].sum()/max(support[1:].sum(),1)),valid_rejected=float(cm[0,1:].sum()/max(support[0],1))))
    return dict(subject_macro_balanced_error=float(np.mean([v['balanced_error'] for v in rows])),per_user=rows,area_mae=area_sum/max(area_count,1),label_kind='frozen visible-pupil-area pseudo-quality; unknown separate',test_opened=False)


def main():
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'train.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    if (OUT/'complete.json').exists():return
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(3407);torch.backends.cudnn.benchmark=True
    d,tr,va=load_all();model=Gate().cuda();opt=torch.optim.Adam(model.parameters(),lr=.001);gen=torch.Generator().manual_seed(3407)
    counts=torch.bincount(d['label'][tr],minlength=3);weights=(counts.sum()/counts.clamp_min(1)).float().sqrt();weights/=weights.mean()
    epoch=bad=halves=0;best=float('inf');lr=.001;history=[];wall=0.;batch=512
    if (OUT/'last.pt').exists():
        ck=torch.load(OUT/'last.pt',map_location='cuda',weights_only=False);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        epoch,bad,halves,best,lr,wall=(ck[k] for k in ('epoch','bad','halves','best','lr','wall'));history=ck['history'];gen.set_state(ck['rng'].cpu())
    save(OUT/'protocol.json',dict(full_train_frames=len(tr),validation_frames=len(va),caps=None,epoch_cap=None,patience=5,halvings=5,rollback='best model and optimizer; cumulativeLR; continue after fifth',
        train_class_counts=counts.tolist(),class_weights=weights.tolist(),architecture='three strided convolutions, whole-eye global mean+max and photometry, three quality logits plus area',
        parameters=sum(p.numel() for p in model.parameters()),input_wh=[48,32],native_wh=[346,260],conv_linear_MAC_per_frame=193672,
        objective='sqrt inverse-frequency CE plus area auxiliary; selection equal-user balanced class recall',data='all27 manifest TRAIN/VAL splits; no TEST evaluation',pseudo_labels=True))
    def state():return dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,bad=bad,halves=halves,best=best,lr=lr,wall=wall,history=history,rng=gen.get_state())
    while True:
        stop();epoch+=1;model.train();start=time.perf_counter();seen=0;loss_sum=0.
        order=tr[torch.randperm(len(tr),generator=gen).cuda()]
        for ids in order.split(batch):
            stop();logits,ratio=model(d['images'][ids].float()/255);opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(logits,d['label'][ids],weight=weights);ok=torch.isfinite(d['area'][ids])
            if ok.any():loss+=.2*F.smooth_l1_loss(ratio[ok],d['area'][ids][ok])
            if not torch.isfinite(loss):raise ValueError('Nonfinite quality loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();seen+=len(ids);loss_sum+=float(loss.detach())*len(ids)
        assert seen==len(tr)
        val=evaluate(model,d,va,batch);metric=val['subject_macro_balanced_error'];seconds=time.perf_counter()-start;wall+=seconds
        best,bad,halves,lr,action=next_schedule(best,metric,bad,halves,lr)
        history.append(dict(epoch=epoch,validation=val,train_loss=loss_sum/seen,frames_seen=seen,best=best,lr_next=lr,halves=halves,action=action,seconds=seconds))
        if action=='improved':checkpoint(OUT/'best.pt',state())
        if action=='rollback_best_and_halve':
            ck=torch.load(OUT/'best.pt',map_location='cuda',weights_only=False);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
            for g in opt.param_groups:g['lr']=lr
        checkpoint(OUT/'last.pt',state());save(OUT/'history.json',history);status('converged' if action=='converged' else 'epoch_complete',epoch=epoch,best_balanced_error=best,halves=halves,seconds=wall)
        print(json.dumps(dict(epoch=epoch,balanced_error=metric,best=best,action=action,seconds=seconds)),flush=True)
        if action=='converged':save(OUT/'complete.json',dict(epochs=epoch,best_balanced_error=best,seconds=wall,next='Replay trained quality gate with full hybrid; measure coverage, false-valid and blink recovery before replacing offline gate'));return

if __name__=='__main__':
    try:main()
    except BaseException as ex:status('stopped' if isinstance(ex,KeyboardInterrupt) else 'failed',error=repr(ex));raise

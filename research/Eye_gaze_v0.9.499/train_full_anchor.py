"""Full-EBV baseline A, phase1: learn the CNN anchor/geometry/quality for fixed-N SNN tracking.
Every TRAIN frame participates in quality training; gaze rejects blink/unknown.
This phase is explicitly the image anchor, not a finished hybrid tracking result.
"""
from pathlib import Path
from datetime import datetime,timezone
import os,sys,json,time,hashlib,msvcrt
R=Path(__file__).resolve().parent
sys.path[:0]=[str(R.parent/'Eye_gaze_v0.9.12/deps'),str(R.parent/'Eye_gaze_v0.9.443')]
import numpy as np,torch,cv2
from torch import nn
from torch.nn import functional as F
from cnn_model import SharedCNN,heatmap,shape_log
from prepare_full_training import read,save,stop
OUT=R/'experiments/full_real_anchor_A'

class Anchor(nn.Module):
    def __init__(self,seed=3407):
        super().__init__();self.cnn=SharedCNN(seed);self.shape=nn.Linear(16,3);self.quality=nn.Linear(16,3)
    def forward(self,x):
        o=self.cnn(x);o['shape']=self.shape(o['features']);o['quality']=self.quality(o['features']);return o

def status(stage,**kw):
    save(R/'experiments/full_anchor_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,
       phase='full-recording CNN anchor for fixed-N SNN+CNN',full_hybrid_complete=False,**kw))

def tensor_ray(center,mean,scale,weight):
    x,y=((center.float()-mean)/scale).unbind(1)
    X=torch.stack([x*x,x*y,y*y,x,y,torch.ones_like(x)],1)
    xy=torch.bmm(X[:,None,:],weight).squeeze(1)
    return F.normalize(torch.cat([xy,torch.ones_like(xy[:,:1])],1),dim=1)

def angle(a,b):
    return torch.rad2deg(torch.atan2(torch.linalg.cross(a,b).norm(dim=1),(a*b).sum(1)))

def checkpoint(path,obj):
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(path)

def load_all(report,device):
    # Keep uint8 images on the GPU once; do not decode PNGs or run teachers each epoch.
    entries=[e for e in report['entries'] if any(k in e['role_counts'] for k in ('train','validation'))]
    count=sum(e['role_counts'].get(role,{}).get('frames',0) for e in entries for role in ('train','validation'))
    images=torch.empty((count,1,64,96),dtype=torch.uint8,device=device)
    host={k:[] for k in ('geometry','reference','nominal','quality','area','user','split','mean','scale','weight')}
    cursor=0;support=[]
    for entry in entries:
        stop();u,eye=entry['user'],entry['eye']
        with np.load(entry['index'],allow_pickle=False) as z: d={k:z[k] for k in z.files}
        roles=d['subject_role'];sel=np.flatnonzero(np.isin(roles,['train','validation']) & d.get('source_readable',np.ones(len(roles),bool)))
        if not len(sel):continue
        native=np.load(entry['native_images'],mmap_mode='r',allow_pickle=False)
        for j in range(0,len(sel),256):
            idx=sel[j:j+256]
            resized=np.stack([cv2.resize(native[i],(96,64),interpolation=cv2.INTER_AREA) for i in idx])
            images[cursor+j:cursor+j+len(idx),0]=torch.from_numpy(resized).to(device)
        del native
        cal=entry['calibration']; n=len(sel)
        host['geometry'].append(d['geometry_native'][sel]);host['reference'].append(d['calibrated_pupil_reference_ray'][sel])
        host['nominal'].append(d['settled_nominal_reference_ray'][sel]);host['quality'].append(d['quality_label'][sel])
        host['area'].append(d['area_ratio'][sel]);host['user'].append(np.full(n,u));host['split'].append((roles[sel]=='validation').astype('int64'))
        for k in ('mean','scale','weight'):host[k].append(np.broadcast_to(np.asarray(cal[k],np.float32),(n,*np.asarray(cal[k]).shape)))
        support.append(dict(user=u,eye=eye,rows=n,source_unreadable=entry.get('source_unreadable',0),role_counts=entry['role_counts']));cursor+=n
        status('loading_every_train_validation_frame',loaded=cursor,total=count,user=u,eye=eye)
    # Damaged original PNG rows stay in the full manifest/coverage denominator,
    # but their zero placeholder pages must not enter any learning loss.
    images=images[:cursor];count=cursor
    data={k:torch.as_tensor(np.concatenate(v),device=device,dtype=torch.long if k in ('quality','user','split') else torch.float32) for k,v in host.items()}
    data['images']=images
    data['validation_frame_counts']={u:sum(e['role_counts'].get('validation',{}).get('frames',0) for e in entries if e['user']==u) for u in {e['user'] for e in entries}}
    tr=torch.where(data['split']==0)[0];va=torch.where(data['split']==1)[0]
    good=torch.isfinite(data['geometry']).all(1)&(data['quality']==0)
    shape=torch.full((count,3),float('nan'),device=device);shape[good]=shape_log(data['geometry'][good])
    fit=tr[good[tr]];mu=shape[fit].mean(0);sd=shape[fit].std(0,unbiased=False).clamp_min(.1)
    data['shape']=(shape-mu)/sd
    return data,tr,va,mu,sd,support

@torch.inference_mode()
def evaluate(model,data,va,batch):
    model.eval();errors={};nominal={};counts=dict(data['validation_frame_counts']);confusion=torch.zeros((3,3),dtype=torch.long,device='cuda')
    for ids in va.split(batch):
        stop()
        with torch.autocast('cuda',dtype=torch.float16):o=model(data['images'][ids].float()/255)
        rays=tensor_ray(o['center'],data['mean'][ids],data['scale'][ids],data['weight'][ids])
        known=torch.isfinite(data['reference'][ids]).all(1)
        nom=torch.isfinite(data['nominal'][ids]).all(1)
        err=angle(rays[known],data['reference'][ids][known]);ne=angle(rays[nom],data['nominal'][ids][nom])
        for u in data['user'][ids].unique().tolist():
            errors.setdefault(u,[]).append(err[data['user'][ids][known]==u].cpu())
            nominal.setdefault(u,[]).append(ne[data['user'][ids][nom]==u].cpu())
        pred=o['quality'].argmax(1);lab=data['quality'][ids]
        confusion+=torch.bincount(lab*3+pred,minlength=9).reshape(3,3)
    rows=[];nomrows=[]
    for u in sorted(errors):
        x=torch.cat(errors[u]);y=torch.cat(nominal[u])
        if not len(x):raise ValueError(f'No angular validation support for user{u}')
        rows.append(dict(user=u,mean_deg=float(x.mean()),p90_deg=float(torch.quantile(x,.9)),scored=len(x),all_frames=counts[u],coverage=len(x)/counts[u]))
        nomrows.append(dict(user=u,mean_deg=float(y.mean()) if len(y) else None,scored=len(y)))
    return dict(subject_macro_deg=float(np.mean([x['mean_deg'] for x in rows])),per_user=rows,settled_nominal_per_user=nomrows,
      quality_confusion_true_rows_pred_columns=confusion.cpu().tolist(),primary='all eligible calibrated-pupil ray references, no prediction-quality rejection in primary score',
      label_kind='calibrated teacher pupil reference; nominal fixation metric separately reported',input_wh=[96,64],native_wh=[346,260])

def next_schedule(best,metric,bad,halves,lr):
    improved=metric<best-1e-4
    if improved:return metric,0,halves,lr,'improved'
    bad+=1
    if bad<5:return best,bad,halves,lr,'continue'
    if halves>=5:return best,bad,halves,lr,'converged'
    return best,0,halves+1,lr*.5,'rollback_best_and_halve'

def train(report):
    stop();torch.set_num_threads(4);cv2.setNumThreads(1);torch.manual_seed(3407);torch.cuda.manual_seed_all(3407)
    torch.backends.cudnn.benchmark=True
    data,tr,va,mu,sd,support=load_all(report,'cuda')
    model=Anchor().cuda();opt=torch.optim.Adam(model.parameters(),lr=1e-3);scaler=torch.amp.GradScaler('cuda')
    gen=torch.Generator().manual_seed(3407);history=[];epoch=bad=halves=0;best=float('inf');lr=1e-3;wall=0.;batch=128
    if (OUT/'last.pt').exists():
        c=torch.load(OUT/'last.pt',weights_only=False,map_location='cuda');model.load_state_dict(c['model']);opt.load_state_dict(c['optimizer']);scaler.load_state_dict(c['scaler'])
        epoch,bad,halves,best,lr,wall=(c[k] for k in ('epoch','bad','halves','best','lr','wall'));history=c['history'];gen.set_state(c['sampler_rng'].cpu())
        torch.set_rng_state(c['torch_rng'].cpu());torch.cuda.set_rng_state(c['cuda_rng'].cpu())
    protocol=dict(phase='A/1 full-recording CNN anchor and geometry training',full_hybrid_training_complete=False,
      train_users=sorted(data['user'][tr].unique().tolist()),validation_users=sorted(data['user'][va].unique().tolist()),
      train_frames=len(tr),validation_frames=len(va),support=support,epoch_cap=None,patience=5,halvings=5,
      restore='best model AND optimizer AND AMP scaler at every halving; cumulative current learning rate; fifth followed by more training',
      geometry='native pupil center and log-SPD ellipse, auxiliary quality classes; calibrated angular loss',input_wh=[96,64],native_wh=[346,260],
      all27_archives_verified=True,all54_streams_prepared=True,sample_caps=None,seed=3407,batch=batch,
      source_unreadable_excluded=sum(x['source_unreadable'] for x in support),invalid_source_policy='retain original rows in coverage, exclude damaged-image placeholders from all learning losses',
      next_phase='Use trained CNN anchors with all valid raw-N16 packets, fit/evaluate SNN residual; this phase is not final hybrid tracking performance',
      source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save(OUT/'protocol.json',protocol)
    def state():
        return dict(model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),epoch=epoch,bad=bad,halves=halves,
          best=best,lr=lr,history=history,wall=wall,shape_mean=mu,shape_std=sd,sampler_rng=gen.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
    while True:
        stop();epoch+=1;model.train();started=time.perf_counter();loss_sum=torch.zeros((),device='cuda');seen=0
        order=tr[torch.randperm(len(tr),generator=gen,device='cpu').to('cuda')]
        for ids in order.split(batch):
            stop();opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):o=model(data['images'][ids].float()/255)
            valid=(data['quality'][ids]==0)&torch.isfinite(data['geometry'][ids]).all(1)
            loss=.2*F.cross_entropy(o['quality'].float(),data['quality'][ids])
            if valid.any():
                targets=heatmap(data['geometry'][ids][valid,:2]);logits=o['logits'][valid].float()
                loss+=-(targets*logits.log_softmax(1)).sum(1).mean()+.1*F.smooth_l1_loss(o['shape'][valid].float(),data['shape'][ids][valid])
            ray_valid=torch.isfinite(data['reference'][ids]).all(1)
            if ray_valid.any():
                rays=tensor_ray(o['center'][ray_valid],data['mean'][ids][ray_valid],data['scale'][ids][ray_valid],data['weight'][ids][ray_valid])
                loss+=25*(rays-data['reference'][ids][ray_valid]).square().sum(1).mean()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite full-training loss')
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5.);scaler.step(opt);scaler.update()
            loss_sum+=loss.detach()*len(ids);seen+=len(ids)
            if seen%(batch*200)==0:status('training',epoch=epoch,frames_seen=seen,train_frames=len(tr),lr=lr,halves=halves)
        assert seen==len(tr)
        val=evaluate(model,data,va,batch);metric=val['subject_macro_deg'];torch.cuda.synchronize();seconds=time.perf_counter()-started;wall+=seconds
        best,bad,halves,lr,action=next_schedule(best,metric,bad,halves,lr)
        history.append(dict(epoch=epoch,loss=float(loss_sum)/seen,validation=val,best_deg=best,lr_next=lr,halves=halves,seconds=seconds,frames_seen=seen,action=action))
        if action=='improved':checkpoint(OUT/'best.pt',state())
        if action=='rollback_best_and_halve':
            ck=torch.load(OUT/'best.pt',weights_only=False,map_location='cuda');model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler'])
            for group in opt.param_groups:group['lr']=lr
        checkpoint(OUT/'last.pt',state());save(OUT/'history.json',history)
        status('converged_anchor_phase' if action=='converged' else 'epoch_complete',epoch=epoch,best_deg=best,halves=halves,lr=lr,action=action,seconds=wall)
        print(json.dumps(dict(epoch=epoch,validation_deg=metric,best_deg=best,halves=halves,lr=lr,seconds=seconds,action=action)),flush=True)
        if action=='converged':
            save(OUT/'complete.json',dict(epochs=epoch,best_deg=best,seconds=wall,phase='CNN anchor',full_hybrid_complete=False,next='SNN full-packet residual training and full hybrid validation'))
            return

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'train.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    if (OUT/'complete.json').exists():return
    while True:
        stop();path=R/'experiments/full_training_inventory.json'
        report=read(path) if path.exists() else {}
        quality=read(R/'experiments/full_quality_status.json')
        quality_inventory=R/'experiments/full_quality_inventory.json'
        all_quality=read(quality_inventory).get('all27_complete',False) if quality_inventory.exists() else False
        if report.get('training_ready') and all_quality:break
        status('queued_until_all54_streams_ready',prepared_streams=report.get('completed_streams',0),quality_stage=quality.get('stage'))
        time.sleep(30)
    if report['frames']!=378962 or report['completed_streams']!=54:raise ValueError('Whole dataset required')
    train(report)

if __name__=='__main__':
    try:main()
    except BaseException as ex:
        status('stopped' if isinstance(ex,KeyboardInterrupt) else 'failed',error=repr(ex));raise

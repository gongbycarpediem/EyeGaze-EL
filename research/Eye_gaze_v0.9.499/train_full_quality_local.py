"""Full-recording pupil-local + whole-eye gate using causal cached CNN geometry.
Current image is classified; crop center/scale only comes from previous scheduled
CNN anchors (stride4), never current/future geometry or teacher quality.
"""
from pathlib import Path
from datetime import datetime,timezone
import sys,os,time,json,hashlib,msvcrt
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R))
from train_full_anchor import Anchor,next_schedule,checkpoint
from prepare_full_training import read,save,stop
from train_full_quality_gate import Gate as GlobalGate
import numpy as np,torch,cv2
from torch import nn
from torch.nn import functional as F
OUT=R/'experiments/full_quality_gate_C_local'
CACHE=R/'data/full_quality_C_local'
ANCHOR=R/'experiments/full_real_anchor_A/best.pt'

class Gate(GlobalGate):
    def __init__(self):
        super().__init__();old=self.head;self.head=nn.Linear(68,4)
        with torch.no_grad():
            self.head.weight.zero_();self.head.weight[:,:34].copy_(old.weight);self.head.bias.copy_(old.bias)
    def forward(self,x):
        n=len(x);x=x.reshape(n*2,1,32,48)
        mean=x.mean((2,3));std=x.std((2,3),unbiased=False).clamp_min(1/255)
        z=self.net(((x-mean[:,:,None,None])/std[:,:,None,None]).clamp(-5,5))
        f=torch.cat([z.mean((2,3)),z.amax((2,3)),mean,std],1).reshape(n,68)
        o=self.head(f);return o[:,:3],o[:,3].sigmoid()


def status(stage,**kw):
    save(R/'experiments/full_quality_C_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,**kw))


def past_anchor_indices(t,roles,readable):
    result=np.full(len(t),-1,np.int64);last=-1;since=4
    for i in range(len(t)):
        if i==0 or roles[i]!=roles[i-1] or t[i]-t[i-1]>80000:
            last=-1;since=4
        result[i]=last
        if since>=4 and readable[i]:last=i;since=0
        since+=1
    return result


def crop(image,center,radius):
    w=float(np.clip(6*radius[0],48,300));h=float(np.clip(6*radius[1],40,240))
    M=np.array([[w/48,0,center[0]-w/2+w/96],[0,h/32,center[1]-h/2+h/64]],np.float32)
    return cv2.warpAffine(image,M,(48,32),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)


@torch.inference_mode()
def make_cache(entry,cnn,ck,sha):
    dest=CACHE/f"user{entry['user']}_eye{entry['eye']}";dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():
        meta=read(dest/'complete.json')
        if meta['anchor_sha256']!=sha:raise ValueError('Anchor changed; use new cache experiment')
        return meta
    with np.load(entry['index'],allow_pickle=False) as z:d=dict(z)
    readable=d.get('source_readable',np.ones(len(d['index']),bool))
    sel=np.flatnonzero(np.isin(d['subject_role'],['train','validation'])&readable)
    past=past_anchor_indices(d['timestamp_us'],d['subject_role'],readable)
    assert np.all((past[sel]<sel)&(past[sel]>=-1))
    unique=np.unique(past[sel][past[sel]>=0]);native=np.load(entry['native_images'],mmap_mode='r',allow_pickle=False)
    centers=np.full((len(d['index']),2),np.nan,np.float32);radii=np.full_like(centers,np.nan)
    for a in range(0,len(unique),256):
        stop();ii=unique[a:a+256]
        xx=np.stack([cv2.resize(native[i],(96,64),interpolation=cv2.INTER_AREA) for i in ii])
        x=torch.from_numpy(xx[:,None]).cuda().float()/255
        with torch.autocast('cuda',dtype=torch.float16):o=cnn(x)
        log=o['shape'].float()*ck['shape_std'].cuda()+ck['shape_mean'].cuda()
        mat=torch.stack([log[:,0],log[:,1]/2**.5,log[:,1]/2**.5,log[:,2]],1).reshape(-1,2,2)
        rad=torch.matrix_exp(mat.clamp(-12,12)).diagonal(dim1=1,dim2=2).clamp(16,25600).sqrt()
        centers[ii]=o['center'].float().cpu().numpy();radii[ii]=rad.cpu().numpy()
    out=np.lib.format.open_memmap(dest/'views.npy',mode='w+',dtype=np.uint8,shape=(len(sel),2,32,48));fallback=0
    for k,i in enumerate(sel):
        if k%1024==0:stop()
        im=native[i];global_view=cv2.resize(im,(48,32),interpolation=cv2.INTER_AREA);j=past[i]
        out[k,0]=global_view
        if j>=0 and np.isfinite(centers[j]).all() and np.isfinite(radii[j]).all():out[k,1]=crop(im,centers[j],radii[j])
        else:out[k,1]=global_view;fallback+=1
    out.flush();del out,native
    np.save(dest/'frame_ids.npy',sel,allow_pickle=False);np.save(dest/'past_anchor_ids.npy',past[sel],allow_pickle=False)
    meta=dict(user=entry['user'],eye=entry['eye'],frames=len(sel),full_recording=True,anchor_sha256=sha,cnn_refresh_indices=len(unique),fallback_global_frames=fallback,
        crop_geometry='past predicted CNN only, stride4; role/gap reset; no teacher geometry or quality input',cache=str(dest),test_opened=False)
    save(dest/'complete.json',meta);return meta


def load_all():
    report=read(R/'experiments/full_training_inventory.json');assert report['training_ready'] and report['completed_streams']==54
    count=sum(sum(e['role_counts'].get(k,{}).get('frames',0) for k in ('train','validation')) for e in report['entries'])
    images=torch.empty((count,2,32,48),dtype=torch.uint8,device='cuda');labels=[];areas=[];users=[];roles=[];cursor=0;inventory=[]
    sha=hashlib.sha256(ANCHOR.read_bytes()).hexdigest();ck=torch.load(ANCHOR,map_location='cpu',weights_only=False);cnn=Anchor().cuda().eval();cnn.load_state_dict(ck['model'])
    for e in report['entries']:
        if not any(k in e['role_counts'] for k in ('train','validation')):continue
        status('preparing_causal_local_views',user=e['user'],eye=e['eye'],completed_streams=len(inventory))
        meta=make_cache(e,cnn,ck,sha);inventory.append(meta);dest=Path(meta['cache'])
        sel=np.load(dest/'frame_ids.npy',allow_pickle=False)
        with np.load(e['index'],allow_pickle=False) as z:d=dict(z)
        source=np.load(dest/'views.npy',mmap_mode='r',allow_pickle=False)
        for a in range(0,len(sel),2048):
            stop();chunk=np.array(source[a:a+2048]);images[cursor+a:cursor+a+len(chunk)]=torch.from_numpy(chunk).cuda()
        labels.append(d['quality_label'][sel]);areas.append(d['area_ratio'][sel]);users.append(np.full(len(sel),e['user']));roles.append(d['subject_role'][sel]=='validation')
        cursor+=len(sel);status('loading_full_images',loaded=cursor,all_frames=count,user=e['user'],eye=e['eye'])
    del cnn,ck;torch.cuda.empty_cache();save(OUT/'cache_inventory.json',dict(entries=inventory,anchor_sha256=sha,full_train_validation=True,test_opened=False))
    data=dict(images=images[:cursor],label=torch.tensor(np.concatenate(labels),dtype=torch.long,device='cuda'),area=torch.tensor(np.concatenate(areas),dtype=torch.float32,device='cuda'),user=torch.tensor(np.concatenate(users),device='cuda'))
    role=torch.tensor(np.concatenate(roles),device='cuda');tr=torch.where(~role)[0];va=torch.where(role)[0]
    assert len(tr)==261663 and len(va)==41969
    return data,tr,va


def check():
    torch.set_num_threads(1);torch.manual_seed(3407);base=GlobalGate()
    torch.manual_seed(3407);m=Gate();x=torch.rand(8,2,32,48)
    p1,q1=base(x[:,:1]);p2,q2=m(x);torch.testing.assert_close(p1,p2);torch.testing.assert_close(q1,q2)
    t=np.arange(12)*40000;roles=np.full(12,'train',dtype='U16');readable=np.ones(12,bool)
    idx=past_anchor_indices(t,roles,readable);assert idx.tolist()==[-1,0,0,0,0,4,4,4,4,8,8,8]
    roles[7:]='validation';idx=past_anchor_indices(t,roles,readable);assert idx[7]==-1 and idx[8]==7
    t[6:]+=100000;idx=past_anchor_indices(t,roles,readable);assert idx[6]==-1
    yy,xx=np.mgrid[:260,:346];ramp=np.clip(xx,0,255).astype('uint8');c=crop(ramp,np.array([160.,130.]),np.array([8.,8.]));assert abs(float(c.mean())-160)<1
    # Native actual frame reaches both branches and has finite backward gradients.
    entries=read(R/'experiments/full_training_inventory.json')['entries'];e=next(z for z in entries if z['user']==1 and z['eye']==0)
    frame=np.load(e['native_images'],mmap_mode='r')[0];native=np.stack([cv2.resize(frame,(48,32)),crop(frame,np.array([173.,130.]),np.array([15.,15.]))])[None]
    mm=Gate().cuda();logits,area=mm(torch.tensor(native,device='cuda').float()/255);loss=F.cross_entropy(logits,torch.zeros(1,dtype=torch.long,device='cuda'))+area.mean();loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in mm.parameters())
    mac=[0];hooks=[]
    for layer in m.modules():
        if isinstance(layer,nn.Conv2d):hooks.append(layer.register_forward_hook(lambda z,i,o:mac.__setitem__(0,mac[0]+o.numel()*z.in_channels*z.kernel_size[0]*z.kernel_size[1]//z.groups)))
        if isinstance(layer,nn.Linear):hooks.append(layer.register_forward_hook(lambda z,i,o:mac.__setitem__(0,mac[0]+o.numel()*z.in_features)))
    m(x[:1]);[h.remove() for h in hooks];assert mac[0]==387344
    save(OUT/'check.json',dict(passed=True,checks=['global baseline initial output identical','strict past-only anchor, role/gap reset','native affine crop geometry','actual frame CUDA finite backward','conv/linear MAC hook count'],MAC_per_frame=mac[0],performance_claim=False))
    print('PASS causal cached geometry, crop, matched initialization, real-frame backward, MAC count',flush=True)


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
    if '--check' in sys.argv:return check()
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(3407);torch.backends.cudnn.benchmark=True
    d,tr,va=load_all();model=Gate().cuda();opt=torch.optim.Adam(model.parameters(),lr=.001);gen=torch.Generator().manual_seed(3407)
    counts=torch.bincount(d['label'][tr],minlength=3);weights=(counts.sum()/counts.clamp_min(1)).float().sqrt();weights/=weights.mean()
    epoch=bad=halves=0;best=float('inf');lr=.001;history=[];wall=0.;batch=512
    if (OUT/'last.pt').exists():
        ck=torch.load(OUT/'last.pt',map_location='cuda',weights_only=False);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        epoch,bad,halves,best,lr,wall=(ck[k] for k in ('epoch','bad','halves','best','lr','wall'));history=ck['history'];gen.set_state(ck['rng'].cpu())
    save(OUT/'protocol.json',dict(full_train_frames=len(tr),validation_frames=len(va),caps=None,epoch_cap=None,patience=5,halvings=5,rollback='best model and optimizer; cumulativeLR; continue after fifth',
        train_class_counts=counts.tolist(),class_weights=weights.tolist(),architecture='Shared three-conv encoder on whole-eye and pupil-local views; ROI from past stride4 frozen CNN prediction only; global/local mean+max/photometry, quality+area',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),crop_policy='previous anchor, no current/future CNN or teacher geometry, role/gap reset; full-eye fallback before anchor',
        parameters=sum(p.numel() for p in model.parameters()),input_wh=[48,32],views=2,native_wh=[346,260],conv_linear_MAC_per_frame=387344,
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
        if action=='converged':save(OUT/'complete.json',dict(epochs=epoch,best_balanced_error=best,seconds=wall,next='Compare complete globalB/localC confusion and equal-user recalls; replay candidate gate with whole-recording fixedN16 SNN+CNN and NaN/reset/coverage before deployment'));return

if __name__=='__main__':
    try:main()
    except BaseException as ex:status('stopped' if isinstance(ex,KeyboardInterrupt) else 'failed',error=repr(ex));raise

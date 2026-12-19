"""C: Full EBV TRAIN streams fixed-N16 SNN+CNN with effective gaze-sphere calibration.
Our approximate 3D mapping, not the original algorithm or measured anatomy.
Uses unchanged designated CAL; fewer than six targets retain original map.
"""
"""Full-recording fixed raw-N16 signed-IF residual after converged CNN anchor.

Every complete packet in permitted valid TRAIN/VAL segments is encoded. CNN
refreshes every four image arrivals; endpoint predictions use the previous
anchor, before ingesting that endpoint image. Teacher invalidity is the offline
gate for this stage; learned blink-gate confusion is reported separately.
"""
from pathlib import Path
from datetime import datetime,timezone
import os,sys,time,json,hashlib,msvcrt,argparse
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R))
from train_full_anchor import tensor_ray,angle,next_schedule,checkpoint
from prepare_full_training import read,save,stop,DT
from sphere_calibration import calibration_for,tensor_sphere
from context_model import Anchor,ANCHOR_MAC
import numpy as np,torch,cv2
from torch import nn
from torch.nn import functional as F
OUT=R/'experiments/full_real_hybrid_E_context_warm';CACHE=R/'data/full_hybrid_context_warm'
N=16;STRIDE=4


def selected_anchor():
    # PacketIF and geometry helpers can be imported without a previous training run.
    selection=read(R/'experiments/full_context_warm_pipeline/selection.json')
    assert selection['winner'] in ('frozen','joint')
    return selection


def status(stage,**kw):
    save(R/'experiments/full_hybrid_context_warm_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,**kw))


class PacketIF(nn.Module):
    """32 bipolar integrate-and-fire neurons with centered threshold=1.

    Parallel prefix sums give the exact endpoint of the streaming recurrence:
    membrane += charge; spikes=floor(membrane+.5); membrane-=spikes.
    Backprop uses the identity surrogate for this quantization. No future packet
    or current query image enters the corresponding prefix.
    """
    def __init__(self):
        super().__init__();self.current=nn.Linear(16,32,bias=False)
        self.readout=nn.Sequential(nn.Linear(49,64),nn.SiLU(),nn.Linear(64,2))
        nn.init.zeros_(self.readout[-1].weight);nn.init.zeros_(self.readout[-1].bias)

    def charges(self,packets):
        return self.current(packets).tanh()*.25

    def endpoint(self,packets,starts,ends,context,age,ablate=False):
        if ablate:h=context.new_zeros(len(ends),32)
        else:
            charge=self.charges(packets)
            prefix=torch.cat([charge.new_zeros(1,32),charge.cumsum(0)],0)
            h=prefix[ends]-prefix[starts]
            hard=torch.floor(h+.5);h=h+(hard-h).detach()
        c=torch.cat([context,age[:,None]],1)
        active=self.readout(torch.cat([h/32,c],1))
        base=self.readout(torch.cat([torch.zeros_like(h),c],1))
        return 40*torch.tanh((active-base)/40),h


def packet_features(raw,center,radius):
    """All16 events retained; relative geometry and polarity statistics, no denoising count change."""
    x=(raw['x'].astype(np.float32).reshape(-1,N)-center[0])/radius[0]
    y=(raw['y'].astype(np.float32).reshape(-1,N)-center[1])/radius[1]
    p=raw['p'].astype(np.float32).reshape(-1,N)*2-1
    x=np.clip(x,-5,5);y=np.clip(y,-5,5);rho=np.sqrt(x*x+y*y).clip(.05,8)
    w=np.exp(-((rho-1)/.5)**2)
    t=raw['t'].astype(np.int64).reshape(-1,N);dt=t[:,-1]-t[:,0]
    f=np.stack([x.mean(1),y.mean(1),x.std(1),y.std(1),(x*y).mean(1),p.mean(1),
       (p*x).mean(1),(p*y).mean(1),(-p*x/rho*w).mean(1),(-p*y/rho*w).mean(1),
       w.mean(1),np.log1p(dt)/10,np.abs(x).mean(1),np.abs(y).mean(1),rho.min(1)/8,rho.max(1)/8],1)
    return f.astype(np.float16)


@torch.inference_mode()
def image_outputs(model,entry,ck):
    images=np.load(entry['native_images'],mmap_mode='r',allow_pickle=False);all_out=[]
    for a in range(0,len(images),256):
        stop();xx=np.stack([cv2.resize(im,(96,64),interpolation=cv2.INTER_AREA) for im in images[a:a+256]])
        x=torch.from_numpy(xx[:,None]).cuda().float()/255
        with torch.autocast('cuda',dtype=torch.float16):o=model(x)
        log=o['shape'].float()*ck['shape_std'].to('cuda')+ck['shape_mean'].to('cuda')
        matrix=torch.stack([log[:,0],log[:,1]/2**.5,log[:,1]/2**.5,log[:,2]],1).reshape(-1,2,2)
        C=torch.matrix_exp(matrix.clamp(-12,12));radius=C.diagonal(dim1=1,dim2=2).clamp(16,25600).sqrt()
        all_out.append([o['center'].float().cpu().numpy(),o['features'].float().cpu().numpy(),radius.cpu().numpy(),o['quality'].float().argmax(1).cpu().numpy()])
    return [np.concatenate([v[k] for v in all_out]) for k in range(4)]


def prepare_stream(model,entry,ck,sha):
    dest=CACHE/f"user{entry['user']}_eye{entry['eye']}";dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():
        meta=read(dest/'complete.json')
        if meta['anchor_sha256']!=sha:raise ValueError('Anchor changed; use a new cache version')
        return meta
    with np.load(entry['index'],allow_pickle=False) as z:d={k:z[k] for k in z.files}
    cc,context,radius,quality_pred=image_outputs(model,entry,ck)
    allowed=np.isin(d['subject_role'],['train','validation']);ranges=d['packet_ranges']
    expected=sum(int(v[4]) for v in ranges if allowed[v[0]])
    features=np.lib.format.open_memmap(dest/'packets.npy',mode='w+',dtype=np.float16,shape=(expected,16))
    ev=np.memmap(entry['raw_event_file'],mode='r',dtype=DT,shape=(entry['raw_events'],))
    counts=d['packet_count_since_reset'];cursor=0;windows=[];query=[]
    for first,end,raw_start,raw_stop,total,tail in ranges:
        first,end=int(first),int(end)
        if not allowed[first]:continue
        for a in range(first,end-1,STRIDE):
            stop();b=min(a+STRIDE,end-1);p0,p1=int(counts[a]),int(counts[b]);number=p1-p0
            if number<=0:continue
            raw=ev[int(raw_start)+p0*N:int(raw_start)+p1*N]
            if len(raw)!=number*N:raise ValueError('Incomplete raw packet')
            f=packet_features(raw,cc[a],radius[a]);features[cursor:cursor+number]=f
            wid=len(windows);windows.append([cursor,cursor+number,a,b])
            for i in range(a+1,b+1):
                qend=cursor+int(counts[i])-p0
                if qend>cursor:
                    query.append([wid,i,qend,float((d['timestamp_us'][i]-d['timestamp_us'][a])/1e6)])
            cursor+=number
    assert cursor==expected, (cursor,expected)
    features.flush();del features,ev
    windows=np.asarray(windows,np.int64).reshape(-1,4);query=np.asarray(query,np.float64).reshape(-1,4)
    ids=query[:,1].astype(np.int64);wids=query[:,0].astype(np.int64);anchor=windows[wids,2]
    cal=entry['calibration']
    refs=d['calibrated_pupil_reference_ray'][ids];assert np.isfinite(refs).all()
    # Motion stratum comes only from TRAIN-calibrated reference displacement at
    # image timestamps, not independent high-frequency eye-motion ground truth.
    from angular_metrics import error_deg,calibrate
    ref_anchor=calibrate(d['geometry_native'][anchor,:2],cal)
    speed=error_deg(refs,ref_anchor)/np.maximum(query[:,3],.001)
    with (dest/'queries.npz').open('wb') as out:
        np.savez_compressed(out,windows=windows,window_id=wids,frame=ids,packet_end=query[:,2].astype(np.int64),age=query[:,3].astype(np.float32),
          center=cc[anchor],context=context[anchor],target=refs,nominal=d['settled_nominal_reference_ray'][ids],fresh=cc[ids],motion_proxy_deg_s=speed.astype(np.float32),
          user=np.full(len(ids),entry['user'],np.int16),quality_pred=quality_pred[ids],geometry_target=d['geometry_native'][ids,:2])
    role='train' if 'train' in entry['role_counts'] else 'validation'
    conf=np.bincount(d['quality_label'][allowed]*3+quality_pred[allowed],minlength=9).reshape(3,3)
    meta=dict(user=entry['user'],eye=entry['eye'],role=role,packets=expected,raw_events_consumed=expected*N,windows=len(windows),queries=len(ids),
      all_role_frames=int(allowed.sum()),full_recording=True,sample_cap=None,raw_n=N,refresh_images=STRIDE,anchor_sha256=sha,calibration=cal,path=str(dest),
      learned_quality_confusion=conf.tolist(),offline_gate='frozen pseudo-quality; not learned predicted quality',
      packet_coverage='Every complete rawN16 packet in valid same-role segments; no first-N cap',center_native_wh=[346,260])
    save(dest/'complete.json',meta);return meta


class Stream:
    def __init__(self,meta):
        self.meta=meta;self.p=np.load(Path(meta['path'])/'packets.npy',mmap_mode='r',allow_pickle=False)
        with np.load(Path(meta['path'])/'queries.npz') as z:self.d={k:z[k] for k in z.files}
        self.q0=np.searchsorted(self.d['window_id'],np.arange(len(self.d['windows'])+1))

    def batch(self,ids):
        d=self.d;chunks=[];starts=[];ends=[];query_ids=[];offset=0
        for wid in ids:
            a,b,_,_=d['windows'][wid];q=np.arange(self.q0[wid],self.q0[wid+1]);chunks.append(self.p[a:b])
            starts.extend([offset]*len(q));ends.extend((d['packet_end'][q]-a+offset).tolist());query_ids.extend(q.tolist());offset+=b-a
        qi=np.asarray(query_ids,np.int64)
        batch={k:torch.from_numpy(d[k][qi]).cuda() for k in ('center','context','target','nominal','fresh','age','motion_proxy_deg_s','geometry_target')}
        batch['packets']=torch.from_numpy(np.concatenate(chunks).astype(np.float32)).cuda()
        batch['starts']=torch.tensor(starts,device='cuda');batch['ends']=torch.tensor(ends,device='cuda')
        n=len(qi);cal=self.meta['calibration']
        for k in ('mean','scale','weight'):batch[k]=torch.as_tensor(np.asarray(cal[k],np.float32),device='cuda').expand(n,*np.asarray(cal[k]).shape)
        batch['sphere']=self.meta.get('sphere')
        batch['target']=ray(batch['geometry_target'],batch).detach()
        return batch


def ray(center,b):
    if b.get('sphere') is None:return tensor_ray(center,b['mean'],b['scale'],b['weight'])
    return tensor_sphere(center,b['sphere'])


@torch.inference_mode()
def evaluate(model,streams,batch,motion_threshold):
    model.eval();by={};nom={};motion={};coverage={};predicted={};activity=0.;neurons=0
    started=time.perf_counter();packets=0
    for s in streams:
        u=s.meta['user'];by.setdefault(u,dict(hybrid=[],cached_cnn=[],fresh_cnn=[]));nom.setdefault(u,[]);motion.setdefault(u,[])
        coverage[u]=coverage.get(u,0)+s.meta['all_role_frames']
        for a in range(0,len(s.d['windows']),batch):
            stop();b=s.batch(range(a,min(a+batch,len(s.d['windows']))))
            delta,state=model.endpoint(b['packets'],b['starts'],b['ends'],b['context'],b['age'])
            p=ray(b['center']+delta,b);err=angle(p,b['target'])
            by[u]['hybrid'].append(err.cpu().numpy());by[u]['cached_cnn'].append(angle(ray(b['center'],b),b['target']).cpu().numpy())
            by[u]['fresh_cnn'].append(angle(ray(b['fresh'],b),b['target']).cpu().numpy())
            keep=torch.isfinite(b['nominal']).all(1);nom[u].append(angle(p[keep],b['nominal'][keep]).cpu().numpy())
            high=b['motion_proxy_deg_s']>=motion_threshold;motion[u].append(err[high].cpu().numpy())
            activity+=float((state!=0).sum());neurons+=state.numel();packets+=len(b['packets'])
    torch.cuda.synchronize();rows=[]
    for u in sorted(by):
        values={k:np.concatenate(v) for k,v in by[u].items()};y=np.concatenate(nom[u]);hi=np.concatenate(motion[u]);h=values['hybrid']
        rows.append(dict(user=u,mean_deg=float(h.mean()),p90_deg=float(np.percentile(h,90)),cached_cnn_deg=float(values['cached_cnn'].mean()),fresh_cnn_deg=float(values['fresh_cnn'].mean()),
            scored=len(h),all_frames=coverage[u],coverage=len(h)/coverage[u],high_motion_proxy_deg=float(hi.mean()) if len(hi) else None,high_motion_count=len(hi),
            settled_nominal_mean_deg=float(y.mean()) if len(y) else None,settled_nominal_count=len(y)))
    return dict(subject_macro_deg=float(np.mean([v['mean_deg'] for v in rows])),cached_cnn_macro_deg=float(np.mean([v['cached_cnn_deg'] for v in rows])),fresh_cnn_macro_deg=float(np.mean([v['fresh_cnn_deg'] for v in rows])),per_user=rows,
       endpoint_nonzero_neuron_fraction=activity/max(neurons,1),eval_seconds=time.perf_counter()-started,packets=packets,
       primary='sphere mapped teacher pupil-reference degrees; compare complete context D with complete C on identical support',nominal='settled nominal screen targets reported separately',gate='offline frozen pseudo-quality',test_opened=False)


def train(metas, selection=None):
    if selection is None:
        selection=selected_anchor()
    tr=[Stream(m) for m in metas if m['role']=='train'];va=[Stream(m) for m in metas if m['role']=='validation']
    torch.manual_seed(3407);model=PacketIF().cuda();opt=torch.optim.Adam(model.parameters(),lr=.001)
    rng=np.random.default_rng(3407);motion_threshold=float(np.percentile(np.concatenate([s.d['motion_proxy_deg_s'] for s in tr]),75))
    epoch=bad=halves=0;best=float('inf');lr=.001;history=[];wall=0.;batch=64
    expected=sum(s.meta['packets'] for s in tr);queries=sum(s.meta['queries'] for s in tr)
    if (OUT/'last.pt').exists():
        ck=torch.load(OUT/'last.pt',map_location='cuda',weights_only=False);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        epoch,bad,halves,best,lr,wall=(ck[k] for k in ('epoch','bad','halves','best','lr','wall'));history=ck['history'];rng.bit_generator.state=ck['rng']
    save(OUT/'protocol.json',dict(phase='E/2 full-recording N16 SNN after full warm-context comparison; same sphere calibration/architecture/seed',warm_CNN_selection=selection,raw_n=N,CNN_refresh_every_images=STRIDE,
      snn='32 bipolar signed IF neurons, current16->32 tanh, threshold1, exact centered threshold count, identity quantization surrogate',
      full_train_packets_per_epoch=expected,train_queries=queries,train_users=sorted({s.meta['user'] for s in tr}),validation_users=sorted({s.meta['user'] for s in va}),
      caps=None,epoch_cap=None,patience=5,halvings=5,continue_after_fifth=True,reset='blink/unknown/role/gap: raw phase and all state; CNN refresh: neuron state, keep rawN phase',
      supervision='teacher pupil centers mapped to unit sphere; fit only original per-eye CAL; nominal fixation metric separately reported',gating='frozen pseudo-quality offline gate; learned quality confusion reported, not deployed',
      source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),motion_proxy_threshold_deg_s=motion_threshold,
      cost=dict(CNN_MAC_per_refresh=ANCHOR_MAC,SNN_current_MAC_per_rawN16=512,residual_readout_MAC_per_query=6528,
        exclusions='nonlinearities, prefix/IF/memory/feature extraction, image quality gate; no total-energy claim'),batch_windows=batch))
    def state():return dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,bad=bad,halves=halves,best=best,lr=lr,wall=wall,history=history,rng=rng.bit_generator.state)
    while True:
        stop();epoch+=1;model.train();started=time.perf_counter();processed=seen=0;loss_sum=0.
        for si in rng.permutation(len(tr)):
            s=tr[si];order=rng.permutation(len(s.d['windows']))
            for a in range(0,len(order),batch):
                stop();b=s.batch(order[a:a+batch]);opt.zero_grad(set_to_none=True)
                delta,_=model.endpoint(b['packets'],b['starts'],b['ends'],b['context'],b['age'])
                pred=ray(b['center']+delta,b);loss=25*(pred-b['target']).square().sum(1).mean()+1e-5*delta.square().mean()
                if not torch.isfinite(loss):raise ValueError('Nonfinite hybrid loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
                processed+=len(b['packets']);seen+=len(delta);loss_sum+=float(loss.detach())*len(delta)
            status('training_full_SNN',epoch=epoch,packets_seen=processed,expected_packets=expected,lr=lr,halves=halves)
        assert processed==expected and seen==queries,(processed,expected,seen,queries)
        val=evaluate(model,va,batch,motion_threshold);seconds=time.perf_counter()-started;wall+=seconds
        best,bad,halves,lr,action=next_schedule(best,val['subject_macro_deg'],bad,halves,lr)
        history.append(dict(epoch=epoch,validation=val,loss=loss_sum/seen,best_deg=best,lr_next=lr,halves=halves,action=action,seconds=seconds,packets_seen=processed,queries_seen=seen))
        if action=='improved':checkpoint(OUT/'best.pt',state())
        if action=='rollback_best_and_halve':
            ck=torch.load(OUT/'best.pt',map_location='cuda',weights_only=False);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
            for g in opt.param_groups:g['lr']=lr
        checkpoint(OUT/'last.pt',state());save(OUT/'history.json',history)
        print(json.dumps(dict(epoch=epoch,validation_deg=val['subject_macro_deg'],cached_cnn_deg=val['cached_cnn_macro_deg'],best=best,action=action,seconds=seconds,packets=processed)),flush=True)
        status('converged' if action=='converged' else 'epoch_complete',epoch=epoch,best_deg=best,halves=halves,seconds=wall)
        if action=='converged':
            save(OUT/'complete.json',dict(epochs=epoch,best_deg=best,seconds=wall,whole_recordings=True,train_packets_per_epoch=expected,gate='offline frozen pseudo-quality',next='compare frozen A and trained C under identical map on all VAL; do not reopen TEST'))
            return


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--check',action='store_true');args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    if args.check:return check()
    selection=selected_anchor()
    A=R/f"experiments/full_real_anchor_context_warm_{selection['winner']}"
    lock=(OUT/'train.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    if (OUT/'complete.json').exists():return
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.50);cv2.setNumThreads(1)
    while not (A/'complete.json').exists():stop();status('waiting_for_full_CNN_convergence');time.sleep(30)
    report=read(R/'experiments/full_training_inventory.json');assert report['training_ready'] and report['completed_streams']==54
    sha=hashlib.sha256((A/'best.pt').read_bytes()).hexdigest();ck=torch.load(A/'best.pt',map_location='cpu',weights_only=False)
    cnn=Anchor().cuda().eval();cnn.load_state_dict(ck['model']);metas=[]
    for entry in report['entries']:
        if not any(k in entry['role_counts'] for k in ('train','validation')):continue
        stop();status('preparing_all_fixedN_packets',user=entry['user'],eye=entry['eye'],completed_streams=len(metas))
        m=prepare_stream(cnn,entry,ck,sha)
        assert m['anchor_sha256']==sha and m['full_recording']
        m['sphere'],m['sphere_support']=calibration_for(entry)
        metas.append(m);print(json.dumps({k:m[k] for k in ('user','eye','role','packets','queries')}),flush=True)
    save(OUT/'cache_inventory.json',dict(anchor_sha256=sha,entries=metas,train_packets=sum(m['packets'] for m in metas if m['role']=='train'),test_opened=False))
    del cnn,ck;torch.cuda.empty_cache();train(metas,selection)


def check():
    torch.set_num_threads(1);torch.manual_seed(1);m=PacketIF();nn.init.normal_(m.readout[-1].weight,std=.02)
    x=torch.randn(37,16);starts=torch.tensor([0,0,17]);ends=torch.tensor([8,17,37]);ctx=torch.randn(3,16);age=torch.rand(3)
    delta,h=m.endpoint(x,starts,ends,ctx,age);charge=m.charges(x).detach();manual=[]
    for a,b in zip(starts,ends):
        mem=torch.zeros(32);total=torch.zeros(32)
        for v in charge[a:b]:sp=torch.floor(mem+v+.5);mem=mem+v-sp;total+=sp
        manual.append(total)
    torch.testing.assert_close(h.detach(),torch.stack(manual),rtol=0,atol=0)
    changed=x.clone();changed[8:]=torch.randn_like(changed[8:])*20
    d2,_=m.endpoint(changed,starts,ends,ctx,age);torch.testing.assert_close(delta[0],d2[0],rtol=0,atol=0)
    zero,_=m.endpoint(x,starts,ends,ctx,age,ablate=True);assert not zero.any()
    delta.square().mean().backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    # Actual full-stream N phase partition; every packet visited once including
    # windows crossing an image arrival and final shorter refresh window.
    report=read(R/'experiments/full_training_inventory.json');entry=next(e for e in report['entries'] if e['user']==10 and e['eye']==0)
    with np.load(entry['index']) as z:d=dict(z)
    total=0
    for first,end,rs,re,n,tail in d['packet_ranges']:
        for a in range(int(first),int(end)-1,STRIDE):total+=int(d['packet_count_since_reset'][min(a+STRIDE,int(end)-1)]-d['packet_count_since_reset'][a])
    assert total==entry['complete_packets_in_valid_segments']
    save(OUT/'check.json',dict(passed=True,checks=['streaming signed-IF equals prefix endpoints','future packet change cannot affect earlier query','zero-event ablation exactly holds anchor','encoder/readout gradients finite','one whole7304frame stream packet partition exact'],whole_stream_packets=total,trained=False))
    print('PASS: causality, spiking recurrence, finite gradients, entire-stream packet coverage',flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as ex:status('stopped' if isinstance(ex,KeyboardInterrupt) else 'failed',error=repr(ex));raise

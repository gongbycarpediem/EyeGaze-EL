from pathlib import Path
R=Path('F:/Programs/Eye_gaze/Eye_gaze_v0.9.499')
def write(name,s):
    p=R/name;assert not p.exists(),p;p.write_text(s,encoding='utf-8')
write('streaming_eye_tracker.py',r'''"""Live causal gray-frame + rawN16 tracker. No prediction/feature replay caches.

E: independent ROI/gaze clocks with same-frame CNN reuse.
I: shared tracking/search owner. Invalid gaze is NaN, search continues.
Only two CNN records and <16 raw pending events are retained. The inference
interface accepts pixels, arrived events, timestamps and stream boundaries;
it has no ground-truth geometry, gaze, blink or future-frame arguments.
"""
import time
import train_full_hybrid_context_warm as hy
import train_full_quality_local as quality
from context_model import Anchor,ANCHOR_MAC
from search_anchor_controller import SharedAnchorClock
from prepare_full_training import DT
import torch,numpy as np,cv2

class Models:
    def __init__(self,device='cpu'):
        self.device=torch.device(device)
        ck=torch.load(hy.A/'best.pt',map_location=self.device,weights_only=False)
        self.cnn=Anchor().to(self.device).eval();self.cnn.load_state_dict(ck['model'])
        self.mean=ck['shape_mean'].to(self.device);self.std=ck['shape_std'].to(self.device)
        self.gate=quality.Gate().to(self.device).eval()
        self.gate.load_state_dict(torch.load(hy.R/'experiments/full_quality_gate_E_aligned/best.pt',map_location=self.device,weights_only=False)['model'])
        self.snn=hy.PacketIF().to(self.device).eval()
        self.snn.load_state_dict(torch.load(hy.OUT/'best.pt',map_location=self.device,weights_only=False)['model'])
    def tensor(self,x):return torch.as_tensor(x,device=self.device,dtype=torch.float32)
    @torch.inference_mode()
    def anchor(self,image,i,t):
        x=cv2.resize(image,(96,64),interpolation=cv2.INTER_AREA)
        o=self.cnn(self.tensor(x[None,None])/255)
        log=o['shape'].float()*self.std+self.mean
        matrix=torch.stack([log[:,0],log[:,1]/2**.5,log[:,1]/2**.5,log[:,2]],1).reshape(-1,2,2)
        radius=torch.matrix_exp(matrix.clamp(-12,12)).diagonal(dim1=1,dim2=2).clamp(16,25600).sqrt()
        return dict(i=i,t=t,center=o['center'][0].cpu().numpy(),radius=radius[0].cpu().numpy(),context=o['features'][0])
    @torch.inference_mode()
    def classify(self,image,past):
        whole=cv2.resize(image,(48,32),interpolation=cv2.INTER_AREA)
        local=whole if past is None else quality.crop(image,past['center'],past['radius'])
        logits,_=self.gate(self.tensor(np.stack([whole,local])[None])/255)
        return int(logits.argmax(1).item())

class Tracker:
    def __init__(self,models,mode):
        assert mode in ('E','I');self.models=models;self.mode=mode
        self.clock=SharedAnchorClock();self.cache={};self.roi_i=-1
        self.last_i=-1;self.last_t=None;self.last_role=None
        self.calls=0;self.search_calls=0;self.packets=0;self.queries=0;self.gate_calls=0
        self.reset_tracking()
    def reset_tracking(self):
        self.gaze=None;self.tail=np.empty(0,dtype=DT);self.anchor_packets=0
        self.membrane=torch.zeros(32,dtype=torch.float64,device=self.models.device)
        self.spikes=torch.zeros_like(self.membrane)
    def reset_all(self):
        self.reset_tracking();self.cache={};self.roi_i=-1;self.clock=SharedAnchorClock()
    @torch.inference_mode()
    def integrate(self,events):
        raw=np.concatenate([self.tail,events]) if len(self.tail) else events
        number=len(raw)//16;end=number*16
        self.tail=np.array(raw[end:],copy=True)
        if number:
            f=hy.packet_features(raw[:end],self.gaze['center'],self.gaze['radius']).astype(np.float32)
            charge=self.models.snn.charges(self.models.tensor(f)).double().sum(0)
            self.membrane+=charge
            fired=torch.floor(self.membrane+.5);self.spikes+=fired;self.membrane-=fired
            self.anchor_packets+=number;self.packets+=number
        assert len(self.tail)<16
        return number
    @torch.inference_mode()
    def predict(self,t):
        if not self.anchor_packets:return np.full(2,np.nan,np.float32)
        snn=self.models.snn;h=self.spikes.float()[None]/32
        age=self.models.tensor([[(t-self.gaze['t'])/1e6]])
        c=torch.cat([self.gaze['context'][None],age],1)
        a=snn.readout(torch.cat([h,c],1));b=snn.readout(torch.cat([torch.zeros_like(h),c],1))
        self.queries+=1
        return self.gaze['center']+(40*torch.tanh((a-b)/40))[0].cpu().numpy()
    @torch.inference_mode()
    def step(self,i,t,image,events,role='validation',readable=True):
        boundary=self.last_t is None or i!=self.last_i+1 or role!=self.last_role or t-self.last_t>80000
        if boundary:self.reset_all()
        self.last_i=i;self.last_t=int(t);self.last_role=role
        if not readable or role not in ('train','validation'):
            self.reset_all();return dict(prediction=np.full(2,np.nan,np.float32),quality=2,cnn_calls=0,packets=0,gate_anchor=-1,gaze_anchor=-1)
        if len(events):assert events['t'][-1]<=t
        past_i=self.clock.before(i,t,role,readable) if self.mode=='I' else self.roi_i
        past=self.cache.get(past_i);assert past_i<0 or past is not None
        assert past_i<i
        q=self.models.classify(image,past);self.gate_calls+=1
        was_tracking=self.gaze is not None;old_gaze_i=self.gaze['i'] if was_tracking else -1
        pred=np.full(2,np.nan,np.float32);packets=0
        if q!=0:self.reset_tracking()
        elif was_tracking:
            packets=self.integrate(events);pred=self.predict(t)
        else:self.reset_tracking()  # Current frame is a new event origin; no earlier events enter.
        gaze_refresh=q==0 and (not was_tracking or i-old_gaze_i>=4)
        if self.mode=='I':
            refresh=self.clock.after(i,q);self.roi_i=self.clock.anchor
            assert not gaze_refresh or refresh
        else:
            roi_refresh=self.roi_i<0 or i-self.roi_i>=4
            if roi_refresh:self.roi_i=i
            refresh=roi_refresh or gaze_refresh
        if refresh:
            self.cache[i]=self.models.anchor(image,i,t);self.calls+=1
            if q!=0:self.search_calls+=1
        if gaze_refresh:
            pending=self.tail;self.reset_tracking();self.tail=pending
            self.gaze=self.cache[i]
        keep={self.roi_i}
        if self.gaze is not None:keep.add(self.gaze['i'])
        self.cache={k:v for k,v in self.cache.items() if k in keep}
        assert len(self.cache)<=2
        if q!=0 or not was_tracking:assert np.isnan(pred).all()
        if np.isfinite(pred).all():assert old_gaze_i<i
        return dict(prediction=pred,quality=q,cnn_calls=int(refresh),packets=packets,gate_anchor=past_i,gaze_anchor=old_gaze_i)
    def counted_mac(self):return self.calls*ANCHOR_MAC+self.gate_calls*387344+self.packets*512+self.queries*6528
''')
write('check_streaming_eye_tracker.py',r'''"""Engineering equivalence on TRAIN events only; no performance conclusion."""
from pathlib import Path
import streaming_eye_tracker as rt
from prepare_full_training import read,save,packet_index,DT
import numpy as np,torch,cv2
R=Path(__file__).resolve().parent
torch.set_num_threads(1);cv2.setNumThreads(1)
e=next(e for e in read(R/'experiments/full_training_inventory.json')['entries'] if e['user']==10 and e['eye']==0)
with np.load(e['index']) as z:t=z['timestamp_us'][:24]
images=np.load(e['native_images'],mmap_mode='r');ev=np.memmap(e['raw_event_file'],mode='r',dtype=DT,shape=(e['raw_events'],))
ends=np.searchsorted(ev['t'],t,side='right')
q=np.zeros(len(t),np.int64);q[6:9]=1;q[16]=2
m=rt.Models('cpu');real_classify=m.classify
results=[]
for mode in ['E','I']:
    model=rt.Tracker(m,mode);outputs=[];anchors={};cursor=0
    for i,time_us in enumerate(t):
        m.classify=lambda im,past,i=i:int(q[i])
        out=model.step(i,int(time_us),images[i],ev[cursor:ends[i]],role='train');outputs.append(out);cursor=int(ends[i])
        if model.gaze is not None and model.gaze['i']==i:anchors[i]=model.gaze.copy()
    plan=packet_index(t,ev['t'],q==0,np.full(len(t),'train'),n=16);count=plan['packet_count_since_reset'];expected=np.full((len(t),2),np.nan,np.float32)
    with torch.inference_mode():
        for first,end,rs,re,total,tail in plan['packet_ranges']:
            for a in range(int(first),int(end)-1,4):
                b=min(a+4,int(end)-1);p0=int(count[a]);number=int(count[b])-p0
                if not number:continue
                raw=ev[int(rs)+p0*16:int(rs)+(p0+number)*16];anchor=anchors[a]
                f=rt.hy.packet_features(raw,anchor['center'],anchor['radius']).astype(np.float32)
                for i in range(a+1,b+1):
                    n=int(count[i])-p0
                    if n:
                        delta,_=m.snn.endpoint(torch.from_numpy(f),torch.tensor([0]),torch.tensor([n]),anchor['context'][None],torch.tensor([(t[i]-t[a])/1e6],dtype=torch.float32))
                        expected[i]=anchor['center']+delta[0].numpy()
    pred=np.stack([x['prediction'] for x in outputs]);assert np.array_equal(np.isfinite(pred),np.isfinite(expected))
    np.testing.assert_allclose(pred,expected,atol=2e-4,rtol=0,equal_nan=True)
    assert model.packets==int(plan['packet_ranges'][:,4].sum())
    assert np.isnan(pred[q!=0]).all() and np.isnan(pred[plan['packet_ranges'][:,0]]).all()
    # Run native classifier too; altered teacher labels never enter this interface.
    m.classify=real_classify;fresh=rt.Tracker(m,mode);o=fresh.step(0,int(t[0]),images[0],ev[:ends[0]],role='train')
    assert np.isnan(o['prediction']).all() and o['quality'] in (0,1,2)
    results.append(dict(mode=mode,packets=model.packets,CNN_calls=model.calls,max_native_numeric_difference=float(np.nanmax(np.abs(pred-expected))),retained_CNN_records=len(model.cache),pending_events=len(model.tail)))
save(R/'experiments/streaming_runtime_preflight.json',dict(passed=True,results=results,checks=['realTRAINevents complete rawN16 count','streaming IF vs batched endpoint','tail preserved across CNN refresh','blink unknown clear rawphase and neurons','firstvalid waitN16','strictpast gaze/CNN shared reuse','at most2CNN records and15pendingevents','actual image learned gate path'],test_opened=False,training_data=False,performance_claim=False))
print('PASS live raw-event tracker: real TRAIN packet equivalence, NaN/reset, bounded CNN cache, no prediction precompute')
''')
write('benchmark_full_streaming_cpu.py',r'''"""All VAL E/I live causal CPU inference. Models FP32, no precomputed CNN outputs.

Timing includes native-image view access, resizing/cropping, actual neural
inference, rawN16 feature extraction, state/cache maintenance. File opening,
index loading, metrics/calibration scoring and PNG decode are excluded.
This is CPU deployment evidence while unrelated training may share the host;
it does not estimate GPU latency, measured energy, or high-frequency truth.
"""
from pathlib import Path
from datetime import datetime,timezone
import os,time,json,msvcrt
import streaming_eye_tracker as rt
from prepare_full_training import read,save,stop,DT
from replay_quality_search_owner import map_ray
from angular_metrics import error_deg
import numpy as np,torch,cv2
R=Path(__file__).resolve().parent;OUT=R/'experiments/full_streaming_cpu'
def status(stage,**kw):save(R/'experiments/full_streaming_cpu_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,**kw))

def one(entry,meta,mode,models,images,d,ev,end):
    out=OUT/f'{mode}_user{entry["user"]}_eye{entry["eye"]}'
    if out.with_suffix('.json').exists():return read(out.with_suffix('.json'))
    tracker=rt.Tracker(models,mode);n=len(d['index']);role=d['subject_role']=='validation';readable=d.get('source_readable',np.ones(n,bool))
    pred=np.full((n,2),np.nan,np.float32);quality=np.full(n,2,np.int8);latency=np.full(n,np.nan);calls=np.zeros(n,np.int8);packet_counts=np.zeros(n,np.int64);gate_anchor=np.full(n,-1,np.int64);gaze_anchor=np.full(n,-1,np.int64)
    cursor=0;started=time.perf_counter()
    for i,t in enumerate(d['timestamp_us']):
        if i%256==0:stop();status('live_full_VAL',mode=mode,user=entry['user'],eye=entry['eye'],frame=i,frames=n,seconds=time.perf_counter()-started)
        begin=time.perf_counter()
        raw=ev[cursor:int(end[i])];image=images[i] if readable[i] else None
        o=tracker.step(i,int(t),image,raw,str(d['subject_role'][i]),bool(readable[i]));cursor=int(end[i])
        if role[i]:latency[i]=(time.perf_counter()-begin)*1000
        pred[i]=o['prediction'];quality[i]=o['quality'];calls[i]=o['cnn_calls'];packet_counts[i]=o['packets'];gate_anchor[i]=o['gate_anchor'];gaze_anchor[i]=o['gaze_anchor']
    wall=time.perf_counter()-started
    # Reference and labels are consulted only here, after inference has finished.
    rays=map_ray(pred,meta);ref=map_ray(d['geometry_native'][:,:2],meta);good=role&(d['quality_label']==0)&np.isfinite(d['calibrated_pupil_reference_ray']).all(1)&np.isfinite(ref).all(1)
    finite=np.isfinite(rays).all(1)&role;scored=good&finite;err=np.full(n,np.nan);err[scored]=error_deg(rays[scored],ref[scored])
    nom=d['settled_nominal_reference_ray'];keep=finite&np.isfinite(nom).all(1);nomerr=np.full(n,np.nan);nomerr[keep]=error_deg(rays[keep],nom[keep])
    np.savez_compressed(out.with_suffix('.npz'),frame_index=d['index'],timestamp_us=d['timestamp_us'],role=role,quality_true=d['quality_label'],quality_predicted=quality,prediction_center_native=pred,prediction_ray=rays,error_reference_deg=err,nominal_error_deg=nomerr,latency_ms=latency,cnn_calls=calls,packets=packet_counts,gate_anchor=gate_anchor,gaze_anchor=gaze_anchor)
    recover=[];failed=0
    for i in range(1,n):
        if not (role[i] and role[i-1] and d['quality_label'][i]==0 and d['quality_label'][i-1]!=0):continue
        j=i
        while j<n and role[j] and d['quality_label'][j]==0 and not finite[j]:j+=1
        if j<n and role[j] and d['quality_label'][j]==0:recover.append(float((d['timestamp_us'][j]-d['timestamp_us'][i])/1000))
        else:failed+=1
    measured=latency[np.isfinite(latency)]
    r=dict(mode=mode,user=entry['user'],eye=entry['eye'],role_frames=int(role.sum()),source_readable=int((role&readable).sum()),scored=int(scored.sum()),reference_valid=int(good.sum()),reference_error_sum=float(np.nansum(err)),nominal_count=int(keep.sum()),nominal_error_sum=float(np.nansum(nomerr)),invalid_frames=int((role&(d['quality_label']!=0)).sum()),invalid_outputs=int((finite&(d['quality_label']!=0)).sum()),outputs=int(finite.sum()),CNN_calls=tracker.calls,search_CNN_calls=tracker.search_calls,packets=tracker.packets,queries=tracker.queries,MAC=tracker.counted_mac(),timed_seconds=float(measured.sum()/1000),loop_wall_seconds=wall,frame_mean_ms=float(measured.mean()),frame_p50_ms=float(np.median(measured)),frame_p95_ms=float(np.percentile(measured,95)),recovery_delay_ms=recover,recovery_failed_runs=failed,max_CNN_cache_records=2,max_pending_events=15,full_validation_stream=True,test_opened=False)
    save(out.with_suffix('.json'),r);return r

def main():
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'benchmark.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    if (OUT/'complete.json').exists():return
    assert read(R/'experiments/streaming_runtime_preflight.json')['passed'];stop();torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    models=rt.Models('cpu');entries=[e for e in read(R/'experiments/full_training_inventory.json')['entries'] if 'validation' in e['role_counts']]
    assert len(entries)==8
    metas={(m['user'],m['eye']):m for m in read(rt.hy.OUT/'cache_inventory.json')['entries']}
    # TRAIN image warmup only; measured VAL is never discarded as a speed warmup.
    warm=next(e for e in read(R/'experiments/full_training_inventory.json')['entries'] if e['user']==10 and e['eye']==0)
    im=np.load(warm['native_images'],mmap_mode='r')[100];a=models.anchor(im,0,0)
    for _ in range(8):models.classify(im,a);models.anchor(im,0,0)
    rows=[]
    for k,e in enumerate(entries):
        stop();status('loading_stream',user=e['user'],eye=e['eye'],completed=len(rows))
        with np.load(e['index']) as z:d=dict(z)
        images=np.load(e['native_images'],mmap_mode='r');ev=np.memmap(e['raw_event_file'],mode='r',dtype=DT,shape=(e['raw_events'],))
        end=np.searchsorted(ev['t'],d['timestamp_us'],side='right')
        for mode in (['E','I'] if k%2==0 else ['I','E']):rows.append(one(e,metas[(e['user'],e['eye'])],mode,models,images,d,ev,end))
        del images,ev
    summary={}
    for mode in ['E','I']:
        rs=[x for x in rows if x['mode']==mode];users=[]
        for u in [2,21,22,23]:
            es=[x for x in rs if x['user']==u];total=lambda key:sum(x[key] for x in es)
            users.append(dict(user=u,reference_deg=total('reference_error_sum')/max(1,total('scored')),nominal_deg=total('nominal_error_sum')/max(1,total('nominal_count')),coverage=total('scored')/total('reference_valid')))
        summary[mode]=dict(reference_deg=float(np.mean([u['reference_deg'] for u in users])),nominal_deg=float(np.mean([u['nominal_deg'] for u in users])),coverage=float(np.mean([u['coverage'] for u in users])),invalid_outputs=sum(x['invalid_outputs'] for x in rs),recovery_failed_runs=sum(x['recovery_failed_runs'] for x in rs),CNN_calls=sum(x['CNN_calls'] for x in rs),MAC=sum(x['MAC'] for x in rs),timed_seconds=sum(x['timed_seconds'] for x in rs),role_frames=sum(x['role_frames'] for x in rs),per_user=users)
        assert sum(x['source_readable'] for x in rs)==41969
    save(OUT/'complete.json',dict(utc=datetime.now(timezone.utc).isoformat(),variants=summary,rows=rows,CPU_speedup_E_over_I=summary['E']['timed_seconds']/summary['I']['timed_seconds'],CPU_time_reduction_percent=100*(1-summary['I']['timed_seconds']/summary['E']['timed_seconds']),scope='All8VAL streams, actual CPUFP32 models, no precomputed CNN or prediction caches; paired E/I order alternates across eyes; oneCPUthread, shared host with ongoingGPUtraining; includes perframe native-image access/resize/crop/gate/CNN/rawN16 features/SNN/state; excludes file opening/indexloading/PNG decoding and calibration/scoring. Both modes count actual search/terminalCNNcalls. Not isolatedGPUlatency or energy.',test_opened=False));status('complete',streams=8,variants=2)
if __name__=='__main__':
    try:main()
    except BaseException as e:status('stopped' if isinstance(e,KeyboardInterrupt) else 'failed',error=repr(e));raise
''')
print('Prepared bounded-cache live rawN16 inference and full8stream E/I CPU benchmark')

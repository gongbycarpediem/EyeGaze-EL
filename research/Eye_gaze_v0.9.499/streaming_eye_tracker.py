"""Live causal gray-frame + rawN16 tracker. No prediction/feature replay caches.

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

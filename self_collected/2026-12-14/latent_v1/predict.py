"""Event-only public interface. No target, label, screen coordinates or future events accepted."""
from common import *
from model import Gaze,Tracker,torch,predict
class Online:
    def __init__(self,checkpoint,camera,subject=None,device='cpu'):
        m=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.net=Gaze(m['count']);self.net.load_state_dict(m['state'],strict=True);self.net.eval().to(device)
        self.c=np.asarray(camera,dtype=float)
        if self.c.shape!=(13,) or not np.isfinite(self.c).all() or self.c[2]<=0:raise ValueError('expected sphere offset(2), scale, rotation(9), sign')
        self.uid=m['subjects'].get(subject,0)
        self.ellipse_scale=m.get('val_q95',None)
        self.device=device
        self.reset()
    def reset(self):
        self.buf=np.empty((0,4),dtype=np.int64);self.t=None;self.filter=Tracker()
    def step(self,events,t_us):
        """New events in (previous_t, t_us] with columns t_us,x,y,feature. Supply 320ms at first step."""
        data=np.asarray(events)
        if data.ndim!=2 or data.shape[1]!=4 or not np.isfinite(data).all() or not (data==data.astype('i8')).all():
            raise ValueError('expected integer N x 4 events')
        if self.t is not None and (t_us<=self.t or (len(data) and data[0,0]<=self.t)):raise ValueError('duplicate or nonmonotone clock')
        if len(data) and (np.diff(data[:,0]).min(initial=0)<0 or data[-1,0]>t_us):raise ValueError('unordered or future events')
        if ((data[:,1:3]<0)|(data[:,1:3]>127)).any() or not np.isin(data[:,3],[0,1]).all():raise ValueError('invalid event')
        self.t=int(t_us)
        self.buf=np.concatenate((self.buf,data.astype('i8')))
        self.buf=self.buf[self.buf[:,0]>self.t-320000]
        t,x,y,p=self.buf.T
        good=~np.isin(y*128+x,[79*128+97,57*128+53])
        code=p*1024+y//4*32+x//4
        counts=np.stack([np.bincount(code[good&(t>self.t-lag)],minlength=2048) for lag in [80000,320000]])
        x=counts.reshape(1,4,32,32).clip(0,255).astype('u1')
        o=predict(self.net,x,self.c[None],np.array([self.uid]),self.device)
        pred=self.filter.step(self.t,o['gaze'][0],np.rad2deg(o['sd'][0]/self.c[2]),o['blink'][0])
        axes=None if self.ellipse_scale is None else (o['sd'][0]*self.ellipse_scale).tolist()
        return dict(t_us=self.t,pupil_xy=o['center'][0].tolist(),gaze_deg=pred.tolist(),kappa_deg=o['kappa'][0].tolist(),
                    pupil_ellipse95_semiaxes_px=axes,
                    sd_px=o['sd'][0].tolist(),blink_score=float(o['blink'][0]),off_score=float(o['off'][0]),
                    personalized=self.uid!=0)

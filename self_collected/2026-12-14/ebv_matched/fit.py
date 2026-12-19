"""Paired EBV pretraining and self-capture fine-tuning. Run with the eye_gaze Python."""
import os,sys,time,json,hashlib,argparse
from pathlib import Path
D=Path(__file__).resolve().parent
S=D.parent
sys.path.append(str(S))
import angle_eval as ae
import torch,numpy as np
from torch import nn
from sphere_batch_mapping import CAL_KEYS
from joint_user_batches import mixed_ray
device='cuda'
BATCH=256
def model():
    return nn.Sequential(nn.Conv2d(4,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,24,5,padding=2),nn.SiLU(),
            nn.Conv2d(24,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,1,1),nn.Flatten()).to(device,memory_format=torch.channels_last)
def grid():
    return torch.cartesian_prod(torch.arange(32),torch.arange(32)).flip(1).float().to(device)*4+1.5
def xy(s,g):
    peak=g[s.argmax(1)]
    local=((g[None]-peak[:,None])**2).sum(-1)<=144
    return s.masked_fill(~local,-1e6).softmax(-1)@g

class Data:
    def __init__(self,source):
        self.source=source
        self.g=grid()
        if source!='self':
            x=np.load(D/(source+'.npy'),mmap_mode='r');a=np.load(D/'labels.npz')
            self.tr=np.flatnonzero(a['train']);self.va=np.flatnonzero(~a['train'])
            self.users=a['user'][self.va];eyes=a['eye'][self.va]
            assert set(self.users)=={2,21,22,23}
            m=np.load(ae.OLD/'Eye_gaze_v0.9.500/data/targets.npz')
            mu,me,mt=m['user'],m['eye'],m['timestamp']
            ix=np.empty(len(self.va),dtype='i8')
            for u in np.unique(self.users):
                for side in (0,1):
                    sub=(self.users==u)&(eyes==side)
                    cand=np.flatnonzero((mu==u)&(me==side))
                    assert np.all(np.diff(mt[cand])>0)
                    ix[sub]=cand[np.searchsorted(mt[cand],a['t'][self.va[sub]])]
            np.testing.assert_array_equal(mt[ix],a['t'][self.va])
            np.testing.assert_allclose((m['geometry'][ix,:2]+.5)*[128/346,128/260]-.5,a['Y'][self.va],atol=2e-5)
            assert np.all(m['split'][ix]==1)
            self.cal={k:torch.from_numpy(m[k][ix]) for k in CAL_KEYS}
            self.ref=m['reference'][ix].astype('f')
            self.ok=np.isfinite(self.ref).all(1)
        else:
            a=np.load(S/'filtered.npz')
            x=a['X'];r=a['I']
            self.tr=np.flatnonzero((r<=23)|((r>=28)&(r<=31)))
            self.va=np.flatnonzero((r>=24)&(r<=27))
            self.late=np.flatnonzero(r>=32)
            assert (len(self.tr),len(self.va),len(self.late))==(30922,4977,7349)
            self.cal=json.loads((S/'angular/temporary_calibration.json').read_text())['val']['model']
            self.ref=ae.rays_for(a['Y'][self.va],self.cal)
            self.ok=np.ones(len(self.va),bool)
            self.users=np.ones(len(self.va),dtype='i4')
        self.x=x
        self.y=a['Y']
        assert x.shape==(len(self.y),4,32,32) and np.isfinite(self.y).all()
        self.Y=torch.from_numpy(self.y).to(device)
        self.gpu_x=torch.from_numpy(x).to(device) if source=='self' else None
    def get(self,j):
        x=self.gpu_x[j] if self.gpu_x is not None else torch.from_numpy(self.x[j]).to(device,non_blocking=True)
        return x.float().log1p().contiguous(memory_format=torch.channels_last)
    @torch.no_grad()
    def predict(self,m,ids):
        m.eval()
        return torch.cat([xy(m(self.get(ids[i:i+BATCH])),self.g) for i in range(0,len(ids),BATCH)]).cpu().numpy()
    def score(self,m):
        p=self.predict(m,self.va)
        if self.source=='self':
            ray=ae.rays_for(p,self.cal)
        else:
            native=torch.from_numpy(((p+.5)*[346/128,260/128]-.5).astype('f'))
            ray=mixed_ray(native,self.cal).numpy()
        errors=ae.angles(ray[self.ok],self.ref[self.ok]);u=self.users[self.ok]
        score=np.mean([errors[u==k].mean() for k in np.unique(u)])
        return dict(val_deg=float(score),val_px=float(np.linalg.norm(p-self.y[self.va],axis=1).mean()),va_n=len(p),deg_n=int(self.ok.sum()))

def train(source,name,init,epochs,seed):
    p=D/name
    p.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    d=Data(source)
    net=model()
    if init:
        ck=torch.load(D/init/'best.pt',map_location=device,weights_only=True)
        net.load_state_dict(ck['state'],strict=True)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    log=p/'log.jsonl';log.write_text('')
    def emit(**v):
        line=json.dumps(dict(name=name,**v),allow_nan=False)
        print(line,flush=True)
        with log.open('a') as f:f.write(line+'\n')
    emit(n=len(d.tr),source=source,init=init,seed=seed,epochs=epochs,params=sum(v.numel() for v in net.parameters()))
    if init:emit(epoch=0,**d.score(net))
    best=1e9
    gen=torch.Generator(device='cpu').manual_seed(seed)
    for epoch in range(1,epochs+1):
        start=time.monotonic()
        if epoch==(10 if source=='self' else epochs):opt.param_groups[0]['lr']=.0008
        order=d.tr[torch.randperm(len(d.tr),generator=gen).numpy()]
        net.train(); total=torch.zeros((),device=device)
        for i in range(0,len(order),BATCH):
            j=order[i:i+BATCH]
            inputs=d.get(j);truth=d.Y[torch.as_tensor(j,device=device)]
            s=net(inputs)
            labels=(-((d.g[None]-truth[:,None])**2).sum(-1)/18).softmax(1)
            loss=-(labels*s.log_softmax(1)).sum(1).mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            total+=loss.detach()*len(j)
            if (i//BATCH+1)%400==0:print(name,epoch,i+len(j),'seconds',round(time.monotonic()-start,1),'loss',float(total)/(i+len(j)),flush=True)
        val=d.score(net)
        emit(epoch=epoch,loss=float(total)/len(order),lr=opt.param_groups[0]['lr'],order=hashlib.sha256(order.tobytes()).hexdigest()[:12],**val,seconds=round(time.monotonic()-start,2))
        if val['val_deg']<best:
            best=val['val_deg']
            torch.save(dict(name=name,init=init,state=net.state_dict(),epoch=epoch,seed=seed,**val),p/'tmp.pt')
            (p/'tmp.pt').replace(p/'best.pt')
    emit(complete=True,best=best,peak_mb=round(torch.cuda.max_memory_allocated()/2**20,2))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('steps',nargs='*',default=['matched','post_matched','scratch','fullrate','post_fullrate'])
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    for step in args.steps:
        if step in ['matched','fullrate']:train(step,step,None,5,42)
        else:
            assert step in ['scratch','post_matched','post_fullrate']
            train('self',step+'_'+str(args.seed),None if step=='scratch' else step[5:],12,args.seed)
if __name__=='__main__':main()

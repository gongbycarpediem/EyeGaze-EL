"""Paired EBV FineSpatial transfer. Only training and validation data are used here."""
import sys, os, json, time, hashlib, argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.append(str(ROOT))
from project_paths import RESEARCH
F500=RESEARCH/'Eye_gaze_v0.9.500'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
sys.path.insert(0,str(F500))
import common
from fine_spatial_model import FineSpatial
import numpy as np
import torch
from torch.nn import functional as F
import angle_eval as ae

def filehash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def base_file(seed):
    name='signed_event_fine_spatial64'+('' if seed==3407 else f'_seed{seed}')
    return F500/'experiments'/name/'best.pt'

def new_model(seed,init):
    torch.manual_seed(seed)
    net=FineSpatial()
    if init=='ebv':
        ck=torch.load(base_file(seed),map_location='cpu',weights_only=True)
        net.load_state_dict(ck['model'],strict=True)
        assert ck['epoch']=={3407:34,3408:51}[seed]
    return net

class Samples:
    def __init__(self,device,batch):
        self.device=device;self.batch=batch
        d=np.load(ROOT/'inputs.npz')
        self.ids,self.ticks,self.y=d['I'],d['T'],d['Y']
        self.X=np.load(HERE/'state16.npy',mmap_mode='r')
        self.train=np.flatnonzero((self.ids<=23)|((self.ids>=28)&(self.ids<=31)))
        self.val=np.flatnonzero((self.ids>=24)&(self.ids<=27))
        self.late=np.flatnonzero(self.ids>=32)
        assert (len(self.train),len(self.val),len(self.late))==(30922,4977,7349)
        assert len(self.X)==len(self.ids)
        self.cal=json.loads((ROOT/'angular/temporary_calibration.json').read_text())
        self.scale=torch.tensor([128/346,128/260],device=device)
        self.Y=torch.from_numpy(self.y).to(device)
        self.ref=self.map(self.y[self.val],'val')
    def map(self,xy,split):
        return ae.rays_for(xy,self.cal[split]['model'])
    def get(self,j):
        return torch.from_numpy(self.X[j]).to(self.device,non_blocking=True).float()
    def center(self,o):return (o['center']+.5)*self.scale-.5
    @torch.no_grad()
    def predict(self,net,idx):
        net.eval()
        return torch.cat([self.center(net(self.get(idx[q:q+self.batch]))) for q in range(0,len(idx),self.batch)]).cpu().numpy()
    def validation(self,net):
        p=self.predict(net,self.val)
        e=ae.angles(self.map(p,'val'),self.ref)
        return dict(val_deg=float(e.mean()),val_px=float(np.linalg.norm(p-self.y[self.val],axis=1).mean()))

def run(d,seed,init,epochs,lr):
    label=f'{init}_{seed}'
    path=HERE/label;path.mkdir(exist_ok=True)
    log=path/'train.jsonl'
    def record(**row):
        msg=json.dumps(dict(arm=label,**row),allow_nan=False)
        print(msg,flush=True)
        with log.open('a') as f:f.write(msg+'\n')
    net=new_model(seed,init).to(d.device)
    source=base_file(seed)
    log.write_text('')
    record(params=sum(p.numel() for p in net.parameters()),source=str(source) if init=='ebv' else None,
           source_sha256=filehash(source) if init=='ebv' else None,batch=d.batch,epochs=epochs,lr=lr,device=d.device)
    if init=='ebv':record(epoch=0,**d.validation(net))
    # Auxiliary quality and ellipse heads have no corresponding labels here.
    for name,p in net.named_parameters():
        if any(k in name for k in ('quality','contour')):p.requires_grad_(False)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=lr,weight_decay=1e-4)
    gen=np.random.default_rng(seed)
    grid=(net.base.out.xy+.5)*d.scale-.5
    best=float('inf')
    for epoch in range(1,epochs+1):
        start=time.monotonic()
        order=gen.permutation(d.train)
        net.train()
        total=torch.zeros(2,device=d.device)
        for startj in range(0,len(order),d.batch):
            j=order[startj:startj+d.batch]
            x=d.get(j);y=d.Y[torch.as_tensor(j,device=d.device)]
            opt.zero_grad(set_to_none=True)
            o=net(x)
            logits=o['logits']
            pred=d.center(o)
            target=(-((grid[None]-y[:,None])**2).sum(2)/18.).softmax(1)
            heat=-(target*logits.log_softmax(1)).sum(1).mean()
            loss=heat+F.smooth_l1_loss(pred,y,beta=3.)*.18
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step()
            total+=torch.stack([loss.detach(),(pred.detach()-y).norm(dim=1).mean()])*len(j)
            if (startj//d.batch+1)%250==0:
                print(label,epoch,startj+len(j),'seconds',round(time.monotonic()-start,1),'loss',round(float(total[0])/(startj+len(j)),5),flush=True)
        metric=d.validation(net)
        row=dict(epoch=epoch,n=len(order),train_loss=float(total[0])/len(order),
                 online_train_px=float(total[1])/len(order),**metric,seconds=round(time.monotonic()-start,2))
        record(**row)
        if row['val_deg']<best:
            best=row['val_deg']
            torch.save(dict(state=net.state_dict(),seed=seed,init=init,**row),path/'best.tmp')
            (path/'best.tmp').replace(path/'best.pt')
    record(done=True,best_val_deg=best,peak_mib=torch.cuda.max_memory_allocated()/1024**2 if d.device=='cuda' else None)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=3407)
    ap.add_argument('--epochs',type=int,default=3)
    ap.add_argument('--batch',type=int,default=32)
    ap.add_argument('--lr',type=float,default=.001)
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--arms',nargs='+',default=['ebv','scratch'])
    a=ap.parse_args()
    if a.device=='cuda':
        print('Memory free MB',torch.cuda.mem_get_info()[0]//2**20,flush=True)
    data=Samples(a.device,a.batch)
    for arm in a.arms: run(data,a.seed,arm,a.epochs,a.lr)

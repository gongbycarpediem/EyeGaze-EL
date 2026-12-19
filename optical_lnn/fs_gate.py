"""Causal fusion with event activity dropout and motion-dependent correction."""
from fs_spike import *
from cc_anchor import Anchored
from fs_source import sha,HERE
import fs_fit

class Motion(Spectrum):
    def __init__(self,kind,n):
        super().__init__(kind,n)
        self.spike=Spikes()
        self.update=nn.Sequential(nn.Linear(192+3+9+3+5,96),nn.SiLU(),nn.Linear(96,4))

    def forward(self,*args):
        r=Anchored.forward(self,*args[:-1])
        n=len(r)
        effects=args[4][:n]
        mirror=effects[:,0]>0
        flip=torch.where(mirror[:,None],self.parity[:3],1.)
        event=args[-1][:n]
        h=self.spike(event,mirror)
        geo=args[1][:n,:,:,:3].mean(dim=2)*flip[:,None,:]
        velocity=(12*torch.diff(geo,dim=1)).asinh().flatten(1)
        lag=(8*(geo[:,-1]-r*flip)).asinh()
        act=event.float().mean((1,3))/32.
        q=torch.cat([h,flip*r,velocity,lag,act],-1)
        update=self.update(q)
        amount=update[:,3:].sigmoid()*.4*(effects[:,1:]==0)*(act.sum(1,keepdim=True)>0)
        r=F.normalize(r+flip*amount*update[:,:3].tanh(),dim=-1)
        phase=(flip*r)@self.freq
        features=torch.cat([phase.cos(),phase.sin()],dim=1)
        return F.normalize(r+.07*flip*self.map(features).tanh(),dim=-1)

def training():
    torch.set_num_threads(2)
    p=fs_fit.train_only('Gated')
    fs_fit.network=lambda kind,p:Motion(kind,p.geom.shape[1])
    fs_fit.save(RUN/'gated_source.json',dict(code=sha(__file__),preprocess=sha(HERE/'fs_spike.py')))
    for s in (9501,9502):fs_fit.run('Gated',p,s,32)

if __name__=='__main__':training()

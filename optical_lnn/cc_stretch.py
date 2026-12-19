"""Learn direction-dependent support weights under simulated camera displacement."""
from cc_aug import simulate
from cc_anchor import *
import cc_wide

class Adaptive(Binocular):
    def __init__(self,kind,n):
        super().__init__(kind,n)
        nn=torch.nn
        self.pair=nn.Sequential(nn.Linear(11,32),nn.Tanh(),nn.Linear(32,3))

    def forward(self,patch,geo,dt,active,fx,refs,gold,w):
        a=super().forward(patch,geo,dt,active,fx)
        n=len(refs)
        support=F.normalize(a[n:].reshape(-1,2,3).mean(1),dim=-1)
        resid=gold-support
        resid=resid/(1.+(resid.square().sum(1,keepdim=True)/.22**2)**2)
        flip=torch.where(fx[:1,:1]>0,self.parity[:3],1.)
        h=w[:,:,None]
        q=a[:n,None,:].expand(-1,9,-1)
        k=support[refs]
        r=resid[refs]
        info=torch.cat([q*flip,k*flip,(12*r*flip).asinh(),(q*k).sum(-1,keepdim=True),h],-1)
        gain=self.pair(info).tanh()
        w_eff=h+.7*(h.abs()+.05*(h!=0))*gain
        return F.normalize(a[:n]+(w_eff*r).sum(1),dim=-1)

def start(a,k):
    base=cc_wide.setup(a,k)
    p=AnchorPool.__new__(AnchorPool)
    p.__dict__.update(base.__dict__)
    return build_anchors(p)

if __name__=='__main__':
    torch.set_num_threads(2)
    p=start(train_data(),'train')
    vary=simulate(p)
    models=[fit(p,'stretch',i,90,typ=Adaptive,after=vary) for i in (7201,7202,7203)]
    validate(models,start(val_data(),'val'))

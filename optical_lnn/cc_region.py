"""Supplemental paired experiment on robustness to withheld positions."""
from cc_stretch import *
from cc_hold import avoid

class Region(Adaptive):
    def __init__(self,arm,n):
        super().__init__(arm,n)
        nn=torch.nn
        self.register_buffer('freq',torch.randn(3,192)*torch.logspace(0.,1.8,192)[None,:])
        self.map=nn.Sequential(nn.Linear(384,96),nn.SiLU(),nn.Linear(96,3))

    def forward(self,*args):
        out=super().forward(*args)
        flip=torch.where(args[4][:1,:1]>0,self.parity[:3],1.)
        phase=(flip*out)@self.freq
        basis=torch.cat((torch.cos(phase),torch.sin(phase)),dim=1)
        return F.normalize(out+.06*flip*self.map(basis).tanh(),dim=-1)

def extra_run():
    save(DEST/'region_lock.json',dict(model=digest(__file__),protocol=digest(DEST/'protocol.json'),
          seeds=[7401,7402,7403],report='Mean and component median over directions from three region networks. Also report joint pool with the matched three spectral networks. No change to scoring.'))
    a=train_data()
    p=start(a,'train')
    vary=simulate(p)
    q=start(val_data(),'val')
    reject=avoid(a)
    assert reject==set(map(tuple,json.loads((DEST/'hold.json').read_text())['withheld']))
    for arm in ('region','restricted'):
        if arm=='restricted':
            ok=np.array([tuple(pt) not in reject for pt in a['xy'][p.train]])
            p.train=p.train[ok]
            p.tr=cuda(p.train)
            p.target=p.target[cuda(ok)]
            assert len(p.train)==39116
        models=[fit(p,arm,seed,84,typ=Region,after=vary) for seed in (7401,7402,7403)]
        validate(models,q)

if __name__=='__main__':
    torch.set_num_threads(2)
    extra_run()

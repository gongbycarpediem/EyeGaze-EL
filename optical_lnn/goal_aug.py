"""Simulate different distributions of sparse calibration within TRAIN only."""
from goal_geometry import *


def synth(p,shifts,k=12):
    used=np.union1d(p.used,p.link.cpu().numpy()[p.used])
    assert (p.a['split'][used]==0).all()
    a={k:x[used].copy() for k,x in p.a.items()}
    estimates=[]
    gen=np.random.default_rng(921)
    for view in range(k):
        cal=np.zeros(len(used),bool)
        for u in TRAIN:
            scope=np.flatnonzero((a['user']==u)&a['stable'])
            pts,ids=np.unique(a['xy'][scope],axis=0,return_inverse=True)
            choice=[]
            for xy in np.unique(a['xy'][scope[a['cal'][scope]]],axis=0):
                dist=np.linalg.norm((pts-xy)/np.array([162.,78.]),axis=1)
                near=np.where((dist<=(2.3 if view%2==0 else 1.5))&~np.isin(np.arange(len(pts)),choice))[0]
                choice.append(gen.choice(near))
            cal[scope]=np.isin(ids,choice)
        b=dict(a,cal=cal)
        estimates.append(torch.as_tensor(optics(b,shifts[used]),device='cuda'))
    return torch.as_tensor(used,device='cuda'),estimates


if __name__=='__main__':
    torch.set_num_threads(2)
    p=setup()
    s=np.load(G/'shifts.npy')
    p.geom=torch.as_tensor(optics(p.a,s),device='cuda')
    tr,estimates=synth(p,s)
    original=p.geom[tr].clone()
    class AugStep(z.Step):
        def __init__(self,*args):
            super().__init__(*args)
            self.rng=np.random.default_rng(409)
        def epoch(self,opt,order):
            choice=int(self.rng.integers(16))
            if choice<12:p.geom[tr]=estimates[choice]
            val=super().epoch(opt,order)
            if choice<12:p.geom[tr]=original
            return val
    z.Step=AugStep
    for seed in SEEDS:fit(p,'aug',seed,epochs=128)

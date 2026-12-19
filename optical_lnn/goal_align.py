"""From scratch using raw-pixel periphery registration to model position drift."""
from goal_train import *
from zero_cal import calibrate,describe
from zero_residual import adjust


def make(a,shift,base,arm):
    added=np.zeros((len(base),17),'f4')
    for u in np.unique(a['user']):
        for s in (0,1):
            i=(a['user']==u)&(a['eye']==s)
            spot=a['aux'][i].copy()
            spot[:,:2]-=shift[i,0]
            cal=a['cal'][i]
            m=calibrate(spot[cal],a['xy'][i][cal])
            added[i]=adjust(describe(spot,m),m)
    shift=np.concatenate([shift/10,np.zeros_like(shift[:,:,:1])],axis=2).reshape(len(base),6)
    if arm=='align':
        return np.c_[added,shift]
    if arm=='multi':
        return np.c_[base,shift,np.arcsinh(5*(added[:,:3]-base[:,:3])),added[:,3:6]]
    raise ValueError(arm)


if __name__=='__main__':
    torch.set_num_threads(2)
    p=setup()
    m=json.loads((G/'motion.json').read_text())
    assert m['code']==digest(HERE/'goal_motion.py') and m['data']==digest(G/'shifts.npy')
    assert m['raw']==p.hashes['raw']
    save(G/'alignment.json',dict(code=digest(__file__),motion=m))
    base=p.geom.cpu().numpy()
    for arm in ('align','multi'):
        p.geom=torch.as_tensor(make(p.a,np.load(G/'shifts.npy'),base,arm),device='cuda')
        for seed in SEEDS:fit(p,arm,seed)

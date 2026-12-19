"""Optical, image-conditional continuous regression with the original EBV scorer."""
from cc_stretch import Adaptive,start,simulate
from cc_fuse import Predictive
from cc_train import *
from cc_noise import noise
from cc_settle import settle
from cc_metric import locked,score
import cc_train, sys

D=HERE/'strict'
SEEDS=(9101,9102,9103)

class Velocity(Adaptive,Predictive):
    pass

def init():
    D.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    locked()
    path=D/'protocol.json'
    if not path.exists():path.write_bytes((DEST/'protocol.json').read_bytes())
    assert digest(path)==digest(DEST/'protocol.json')
    assert not set(('cc_spectrum','cc_region','cc_readout','goal_shrink','goal_gate','goal_filter'))&set(sys.modules)

def fit_new(p,name,kind,seeds,epochs,after=None):
    init()
    try:
        cc_train.DEST=D
        return [fit(p,name,s,epochs,typ=kind,after=after) for s in seeds]
    finally:cc_train.DEST=DEST

def meta_only():
    m=dict(np.load(DEST/'cal_keys.npz'),**np.load(DEST/'shift_keys.npz'))
    assert set(m)==set('index ts user eye cal_user cal_ts cal_xy motion cal_motion'.split())
    return m

def adjust(v,c,m):
    return noise(settle(v,m,.35,1.5),c,m)

def summarize(pred):
    v,c=[unit(np.mean([r[k] for r in pred],axis=0)) for k in ('v','c')]
    m=meta_only()
    for name,value in [('raw',v),('personal',adjust(v,c,m))]:
        s=score(value,m)
        print(name, s['macro'],[round(v['mean'],4) for v in s['users'].values()],flush=True)

def evaluate(nets,q):
    m=meta_only()
    assert not q.a['xy'][~q.a['cal']].any()
    for k,v in meta(q).items():np.testing.assert_array_equal(m[k],v)
    pred=[]
    for net,d in nets:
        vals=predict(net,q)
        np.savez_compressed(d/'rays.npz',**vals)
        pred.append(vals)
    summarize(pred)

if __name__=='__main__':
    init()
    p=start(train_data(),'train')
    vary=simulate(p,count=6)
    nets=fit_new(p,'velocity',Velocity,SEEDS,78,vary)
    del p,vary
    evaluate(nets,start(val_data(),'val'))

"""Fresh CAL geometry plus a regularized, local correction for CAL discrepancies."""
import json
import numpy as np
from zero_data import OUT, screen, unit, digest
from zero_cal import describe


def adjust(geom, m):
    dummy=np.zeros((len(m['spot']),8))
    dummy[:,:2]=m['spot']
    src=unit(describe(dummy,m)[:,:3].astype(np.float64))
    dst=screen(np.array(m['points']))
    def kernel(p):
        return np.exp(-np.maximum(1-p@src.T,0.)/.42**2)
    # Attenuate unreliable calibration bursts. No score-window labels.
    regularizer=.12*(1.+(np.array(m['residual_px'])/12.)**4)
    fit=np.linalg.solve(kernel(src)+np.diag(regularizer),dst-src)
    q=unit(geom[:,:3].astype(np.float64))
    value=unit(q+kernel(q)@fit)
    geom[:,3:6]=np.arcsinh((value-q)*4.)
    return geom


def features(a,models,geo):
    geo=geo.copy()
    for key,m in models.items():
        u,s=map(int,key.split('_'))
        ids=(a['user']==u)&(a['eye']==s)
        geo[ids]=adjust(geo[ids],m)
    return geo


if __name__=='__main__':
    import zero_train as t
    t.torch.set_num_threads(2)
    t.torch.set_float32_matmul_precision('highest')
    with (OUT/'train.lock').open('a+b') as lock:
        lock.seek(0)
        t.msvcrt.locking(lock.fileno(),t.msvcrt.LK_NBLCK,1)
        pool=t.Pool()
        models=json.loads((OUT/'calibration.json').read_text())['models']
        pool.geom=t.torch.as_tensor(features(pool.a,models,pool.geom.cpu().numpy()),device='cuda')
        pool.hashes['residual_code']=digest(__file__)
        for seed in t.SEEDS:
            t.train(pool,'residual',seed)

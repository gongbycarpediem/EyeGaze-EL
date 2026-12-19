"""Refit both optical families with fresh initialization for a paired check."""
from st_train import *
from cc_fuse import setup_new,AnchorSpeed
from fx_fast import FX
C=(9301,9302,9303)

def train():
    init()
    FX.mkdir(exist_ok=True)
    assert not any((D/f'{arm}_{s}').exists() for arm in ('stretch','speed') for s in C)
    save(FX/'repeat.json',dict(seeds=C,
        check='previous nearest vs fx_prior.posterior(24). Report six fresh networks and all 18 equally.',
        sources={s:digest(HERE/s) for s in ('fx_prior.py','fx_repeat.py','cc_train.py','cc_metric.py','st_model.py','st_train.py')},
        protocol=digest(DEST/'protocol.json')))
    a=train_data()
    p=start(a,'train')
    vary=simulate(p)
    first=fit_new(p,'stretch',Adaptive,C,90,vary)
    del p,vary
    p=setup_new(a,'train','speed')
    second=fit_new(p,'speed',AnchorSpeed,C,48)
    del p,a
    a=val_data()
    evaluate(first,start(a,'val'))
    evaluate(second,setup_new(a,'val','speed'))

if __name__=='__main__':train()

"""The extra seed group starts only after the cross-eye rule has been recorded."""
from fx_repeat import *

R=(9401,9402,9403)

def main():
    init()
    assert not any((D/f'{arm}_{s}').exists() for arm in ('stretch','speed') for s in R)
    save(FX/'pair_lock.json',dict(seeds=R,protocol=digest(DEST/'protocol.json'),
         sources={k:digest(HERE/k) for k in ['fx_pair.py','fx_predict.py','fx_prior.py','fx_motion.py','fx_finalrun.py','st_model.py']},
         groups=['AB','C','ABC','D','ABCD']))
    a=train_data()
    p=start(a,'train')
    sim=simulate(p)
    one=fit_new(p,'stretch',Adaptive,R,90,sim)
    del p,sim
    p=setup_new(a,'train','speed')
    two=fit_new(p,'speed',AnchorSpeed,R,48)
    # The target-masked raw replay will be the first prediction run.

if __name__=='__main__':main()

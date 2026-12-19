"""Repeat the two selected families with new initialization; use all seeds."""
from cc_fuse import *
import cc_stretch as augs

SEEDS=[7301,7302,7303]
def repeat():
    assert not any((DEST/f'{a}_{s}').exists() for a in ['stretch','speed'] for s in SEEDS)
    save(DEST/'repeat_lock.json',dict(arms=['speed','stretch'],seeds=SEEDS,training=[1,*range(4,21)],
        rule='uniform mean of predictions, cc_readout.corrected. Report both seed sets and their uniform union.',
        source={p.name:digest(p) for p in HERE.glob('cc_*.py')},scorer=digest(DEST/'protocol.json')))
    a=train_data()
    p=augs.start(a,'train')
    vary=augs.simulate(p)
    nets=[fit(p,'stretch',s,90,typ=augs.Adaptive,after=vary) for s in SEEDS]
    del p,vary
    p=setup_new(a,'train','speed')
    speed=[fit(p,'speed',s,48,typ=AnchorSpeed) for s in SEEDS]
    del a,p
    a=val_data()
    validate(nets,augs.start(a,'val'))
    validate(speed,setup_new(a,'val','speed'))

if __name__=='__main__':
    torch.set_num_threads(2)
    repeat()

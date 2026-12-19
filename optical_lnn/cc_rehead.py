"""Predeclare the confirmatory readout run; use different seeds throughout."""
from cc_readout import *
from cc_aug import simulate
from cc_spectrum import Spectrum

def replicate():
    assert not (DEST/'jitter_8201').exists()
    assert not (DEST/'speed_7303'/'rays.npz').exists()
    save(DEST/'readout_lock.json',dict(A=[7201,7202,7203],B=[7301,7302,7303],
          head_A='jitter_8101',head_B='jitter_8201',sources=list(SOURCES),
          primary='Average all 12 speed/stretch rays, correct once. Apply each trained jitter readout, then average the two output rays.',
          additional='Report A and B separately. Spectral raw rays averaged over 3 and 6 seeds.',
          sources_hash={p.name:digest(p) for p in HERE.glob('cc_*.py')},
          protocol=digest(DEST/'protocol.json')))
    a=train_data()
    p=setup_new(a,'train','field')
    fit(p,'field',7301,64,typ=Anchored)
    nets=[fit(p,'spectral',s,60,typ=Spectrum) for s in (7301,7302,7303)]
    p=pool(a,ellipse(a,'train'))
    vary=simulate(p)
    fit(p,'slip',7301,102,after=vary)
    del p,vary,a
    while not (DEST/'speed_7301'/'run.json').is_file():time.sleep(2)
    measurements(7301)
    fitmap(8201,'jitter',7301)
    validate(nets,setup_new(val_data(),'val','field'))

if __name__=='__main__':
    torch.set_num_threads(2)
    replicate()

"""Learn support corrections with wide images or velocity information."""
from cc_relative import *
from cc_motion import moving,Predictive
from cc_wide import context

class AnchorSpeed(Anchored,Predictive):
    pass


def setup_new(a,k,arm):
    g=relative(a,ellipse(a,k))
    p=build_anchors(pool(a,g,cls=AnchorPool))
    if arm=='field':
        xp=DEST/f'{k}_wide.npy'
        if not xp.exists():np.save(xp,context(a))
        p.patch=cuda(np.load(xp))
    if arm=='speed' and k=='train':moving(p)
    return p


if __name__=='__main__':
    import sys
    torch.set_num_threads(2)
    for arm in sys.argv[1:] or ['field','speed']:
        p=setup_new(train_data(),'train',arm)
        typ=AnchorSpeed if arm=='speed' else Anchored
        models=[fit(p,arm,i,epochs=48 if arm=='speed' else 64,typ=typ) for i in (7201,7202,7203)]
        validate(models,setup_new(val_data(),'val',arm))

"""Joint continuous supervision on static and moving prompts from TRAIN only."""
from cc_ellipse import *
from goal_track import Predictive


def moving(p):
    a=p.a
    p.train=np.where(a['stable']|a['pursuit'])[0]
    assert len(p.train)==133337 and not a['split'].any()
    p.tr=cuda(p.train)
    p.target=cuda(screen(a['xy'][p.train]).astype('f4'))
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    a=train_data()
    p=moving(pool(a,ellipse(a,'train'),window=11))
    models=[fit(p,'move',i,epochs=54,typ=Predictive) for i in (7201,7202,7203)]
    a=val_data()
    validate(models,pool(a,ellipse(a,'val'),window=11))

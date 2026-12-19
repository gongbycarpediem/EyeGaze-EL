"""A separate intervention on TRAIN only. Never changes the evaluation set."""
from cc_spectrum import *

def avoid(a):
    pos=np.unique(a['xy'][a['stable']],axis=0)
    remove=np.random.default_rng(817).permutation(len(pos))<len(pos)//4
    reject=set(map(tuple,pos[remove]))
    return reject-set(map(tuple,a['xy'][a['cal']]))

def hold():
    a=train_data()
    p=setup_new(a,'train','field')
    reject=avoid(a)
    include=np.array([tuple(q) not in reject for q in a['xy'][p.train]])
    p.train=p.train[include]
    p.tr=cuda(p.train)
    p.target=p.target[cuda(include)]
    assert not reject&set(map(tuple,a['xy'][p.train]))
    save(DEST/'hold.json',dict(location_count=len(reject),train_frames=len(p.train),
           withheld=np.array(sorted(reject)).tolist(),trainer=digest(__file__)))
    models=[fit(p,'hold',s,60,typ=Spectrum) for s in (7201,7202,7203)]
    validate(models,setup_new(val_data(),'val','field'))

if __name__=='__main__':
    torch.set_num_threads(2)
    hold()

"""Second decoder, locked after experiments on first and second seed sets."""
from goal_verify import infer as reference
from goal_verify import *
from goal_predict import smooth,refine


def forecast(meta,models):
    hs=[]
    assert set(meta)==set(META_FIELDS)
    for m in models:
        x=hypotheses(*m,meta)
        v,c,extended=m
        v=smooth(v,meta['user'],meta['eye'],meta['index'],meta['ts'])
        z=np.stack([refine(v,a,meta['cal_xy'],meta['cal_user'],meta['user'],scale=.6,reg=n)
                    for a in (extended,c) for n in (1.,2.,20.)])
        hs.extend([x,z])
    free=unit(hs[0][0]+hs[0][1]+hs[2][0]+hs[2][1])
    p,g=evidence(np.concatenate(hs),meta,temperature=3.)
    r,z=learn(p,meta,reg=5.,envelope=45.)
    return dict(direction=free,adaptive_angle=p,adaptive_nearest=g,before_snap=r,final=z)


def ensemble(src,tag):
    if tag!='all':return extract(src,tag)
    tags=('development','replication','third')
    return [[unit(np.mean([src[f'{t}_{i}_{key}'] for t in tags],axis=0))
             for key in ('v','c','extended')] for i in (0,1)]

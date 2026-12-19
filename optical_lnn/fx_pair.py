"""Let synchronized gaze dwells support each other in whole-record decoding."""
import numpy as np
from fx_predict import *

def align(meta,stats):
    for user in np.unique(meta['user']):
        left,right=[next(v for v in stats.values() if meta['user'][v['ix'][0]]==user and
                     meta['eye'][v['ix'][0]]==side) for side in [0,1]]
        intervals=[]
        for item in [left,right]:
            times=meta['ts'][item['ix']]
            intervals.append(np.array([[times[s],times[e-1]] for s,e in item['ev']]))
        L,R=intervals
        common=np.maximum(0,np.minimum(L[:,None,1],R[None,:,1])-np.maximum(L[:,None,0],R[None,:,0]))
        span=np.maximum(L[:,None,1],R[None,:,1])-np.minimum(L[:,None,0],R[None,:,0])
        jaccard=common/np.maximum(1,span)
        for li,ri in zip(*np.where(jaccard>.5)):
            a,b=left['k'][li],right['k'][ri]
            if a==b:continue
            # Both eyes must favor the same local candidate and at least one
            # assignment must agree. No unconditional preference for either eye.
            i=left['cost'][li].argmin()
            if i==right['cost'][ri].argmin() and i in (a,b):
                left['k'][li]=right['k'][ri]=i

def paired(x,points,info):
    assert set(info)==set(KEYS+CAL)
    m={k:info[k]for k in KEYS}
    r=drift(x,points,*(m[k] for k in KEYS),.5)
    f=points[posterior(r,points,m).argmin(1)]
    _,stats=decode_events(r,points,m,info,f,32.,4.,6,True)
    align(m,stats)
    return extend(r,m,points,f,stats,.34,.42,.1)

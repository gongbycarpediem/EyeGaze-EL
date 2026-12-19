"""Screen-pixel scoring only. No model, candidate, pupil, or reference override."""
import json,sys
import numpy as np
from fs_source import labels, token, RUN, VALID, sha

VAL_DIGEST="9d08fbcdc88afdfd2c21a5314876a6bdcfa9dd790887bc7b019b05f012f99d2a"
LOCK="e7a507635268a27228c697f03df3f094a12d87cb76f4cd5b978f1a58bca9118a"
KEYS=('user','eye','index','ts')

class Scorer:
    def __init__(self):
        if sha(RUN/'population.json')!=LOCK:raise ValueError('changed population lock')
        self.r=labels('validation')
        if token(self.r)!=VAL_DIGEST:raise ValueError('original source mismatch')
        for item in self.r.values():item.setflags(write=False)

    def score(self,filename):
        with np.load(filename,allow_pickle=False) as f:
            if sorted(f.files)!=sorted([*KEYS,'pred_xy']):raise ValueError('unexpected input fields')
            for k in KEYS:
                if f[k].dtype.kind not in 'iu' or not np.array_equal(f[k],self.r[k]):
                    raise ValueError('mismatched validation '+k)
            p=f['pred_xy']
        if p.shape!=(41969,2) or p.dtype.kind not in 'iuf' or not np.isfinite(p).all():
            raise ValueError('invalid predictions')
        if token(self.r)!=VAL_DIGEST:raise ValueError('reference mismatch')
        mask=self.r['label']
        # The only reference is the column and row from each original EBV filename.
        # Identical geometric transformation is applied to both pixel coordinates.
        def vec(x):
            size=1016./np.hypot(1920,1080)
            pt=np.column_stack([(x.astype('f8')-[960.,540.])*size,np.full(len(x),400.)])
            return pt/np.linalg.norm(pt,axis=1,keepdims=True)
        x=vec(p[mask])
        y=vec(self.r['xy'][mask])
        delta=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(x,y),axis=1),(x*y).sum(1)))
        if not np.isfinite(delta).all():raise ValueError('nonfinite angular error')
        u=self.r['user'][mask]
        stable=self.r['stable'][mask]
        def summarize(select):
            per=[float(delta[(u==j)&select].mean()) for j in VALID]
            n=[int((select&(u==j)).sum()) for j in VALID]
            return dict(macro=float(np.mean(per)),users=per,n=n)
        r=dict(full=summarize(np.ones(len(u),bool)),stable=summarize(stable))
        if r['full']['n']!=[798,13100,13058,13067] or r['stable']['n']!=[247,2589,2588,2587]:
            raise ValueError('modified sample membership')
        return r,p[mask],delta

if __name__=='__main__':
    s=Scorer()
    for name in sys.argv[1:]:print(name,json.dumps(s.score(name)[0]))

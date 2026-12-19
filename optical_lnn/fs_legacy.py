"""Export existing prediction coordinates without consulting the current label."""
import numpy as np
from fs_source import HERE,RUN

def project(x):
    if not (x[:,2]>0.).all():raise ValueError('direction outside forward hemisphere')
    return [960.,540.]+400.*x[:,:2]/x[:,2:]/(1016./np.hypot(1920.,1080.))

def main():
    d=HERE/'continuous'
    with np.load(d/'blind.npz') as s:
        pick=s['split']==1
        ids={k:s[k][pick] for k in ('user','eye','index','ts')}
    keys=np.load(d/'cal_keys.npz')
    for k in ('user','eye','index'):np.testing.assert_array_equal(ids[k],keys[k])
    with np.load(HERE/'fixation'/'final/directions.npz') as f:
        for k in ('user','eye','index','ts'):np.testing.assert_array_equal(f[k],keys[k])
    records=[
        ('end_to_end', d/'extra.npz','full_both_med',True),
        ('timing',d/'predictions.npz','base_AB',True),
        ('direction',d/'predictions.npz','final_AB',True),
        ('candidates',HERE/'fixation'/'final/coords.npz','AB_previous',False),
        ('past',HERE/'fixation'/'final/coords.npz','AB_past',False),
        ('recording',HERE/'fixation'/'final/coords.npz','AB_paired',False)]
    for name,path,key,vec in records:
        y=np.load(path)[key]
        np.savez_compressed(RUN/f'old_{name}.npz',pred_xy=project(y) if vec else y,**ids)

if __name__=='__main__':main()

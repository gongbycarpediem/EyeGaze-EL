from cc_train import *
from goal_geometry import high


def extra(a,x):
    n=len(x)
    d=x[:,:6].reshape(n,2,3).copy()
    pupil=a['aux'][:,:2].copy()
    # Transform the current eye-image position back into its CAL template.
    relative=pupil-np.array([172.,130.])
    A=d[:,:,1:]/100.+np.eye(2)[None]
    aligned=np.linalg.solve(A,(relative-d[:,:,0])[:,:,None])[:,:,0]+[172.,130.]
    aff=np.empty((n,17),'f4')
    for u in np.unique(a['user']):
        for e in (0,1):
            m=(a['user']==u)&(a['eye']==e)
            q=a['aux'][m].copy()
            q[:,:2]=aligned[m]
            c=a['cal'][m]
            aff[m]=high(q,c,a['xy'][m][c],e)
    # Each triplet has horizontal/odd, then two reflection-even components.
    diag=np.c_[d[:,0,0],d[:,1,0],d[:,0,1],d[:,0,2],d[:,1,2],np.zeros(n),
               d[:,1,1],np.zeros(n),np.zeros(n)]/8.
    lights=x[:,6:]/np.array([35.,35.,45.,35.,35.,45.])
    b=stacked(a)
    return np.c_[b,np.arcsinh((aff[:,:3]-b[:,:3])*5),aff[:,3:6],diag,lights].astype('f4')


def cached(a,k):
    path=DEST/f'{k}_aff.npy'
    if path.is_file():return np.load(path)
    geom=extra(a,np.load(DEST/f'{k}_opt.npy'))
    np.save(path,geom)
    return geom


if __name__=='__main__':
    torch.set_num_threads(2)
    a=train_data()
    p=pool(a,cached(a,'train'))
    models=[fit(p,'affine',i) for i in [7201,7202,7203]]
    a=val_data()
    validate(models,pool(a,cached(a,'val')))

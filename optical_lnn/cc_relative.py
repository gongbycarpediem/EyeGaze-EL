"""Measure morphology and local translation relative to CAL-only appearance."""
from cc_ellipse import *
from cc_anchor import AnchorPool,Anchored,build_anchors


def relative(a,geom):
    link,_=links(a)
    unrot=unit(geom[:,:3]+geom[link,:3])
    # Geometry in each triple is reflected as [odd, even, even].
    vec=np.c_[geom[:,[11,10,9, 44,45,46, 47,48,16, 50,15,13, 17,18,14]],
          geom[:,53:56],geom[:,59:62],4*(geom[:,:3]-unrot)]
    out=np.zeros_like(vec)
    for u in np.unique(a['user']):
        for j in (0,1):
            i=np.flatnonzero((a['user']==u)&(a['eye']==j))
            c=i[a['cal'][i]]
            support=[]
            loc=[]
            for pt in np.unique(a['xy'][c],axis=0):
                rows=c[(a['xy'][c]==pt).all(1)]
                support.append(np.median(vec[rows],axis=0))
                loc.append(np.median(unrot[rows],axis=0))
            loc=unit(loc)
            f=lambda x:np.exp((x@loc.T-1.)/.55**2)+.4
            prior=f(unrot[i])@np.linalg.solve(f(loc)+.18*np.eye(len(loc)),support)
            out[i]=np.arcsinh(2*(vec[i]-prior))
    return np.c_[geom,out].astype('f4')


def initialize(a,k,arm):
    g=relative(a,ellipse(a,k))
    if arm=='relation':return pool(a,g)
    return build_anchors(pool(a,g,cls=AnchorPool))


if __name__=='__main__':
    import sys
    torch.set_num_threads(2)
    for arm in sys.argv[1:] or ['relation','adapt']:
        tr=train_data()
        p=initialize(tr,'train',arm)
        net=Binocular if arm=='relation' else Anchored
        models=[fit(p,arm,i,epochs=60,typ=net) for i in (7201,7202,7203)]
        validate(models,initialize(val_data(),'val',arm))

"""Fit individual residuals continuously using the labelled calibration clips only."""
from cc_refine import *

def noise(x,cy,m,reg=.55,gain=1.,pose=.5,mode='smooth',ext=False):
    out=x.copy()
    for user in np.unique(m['user']):
        k=m['user']==user
        use=m['cal_user']==user
        xy=np.unique(m['cal_xy'][use],axis=0)
        sel=[use&(m['cal_xy']==pt).all(1) for pt in xy]
        median=lambda v:np.stack([np.median(v[i],axis=0) for i in sel])
        p=unit(median(cy))
        ct=median(m['cal_ts'])
        shift=median(m['cal_motion'])
        d=xy-to_px(p)
        err=loss(p,ray(xy))
        jitter=np.array([np.median(loss(cy[mask],np.tile(q,(mask.sum(),1)))) for mask,q in zip(sel,p)])
        good=1/(1+(jitter/.75)**4+(err/16.)**6)
        design=lambda z:np.c_[z[:,:2],np.ones(len(z))]
        beta=np.linalg.lstsq(design(p),shift,rcond=None)[0]
        h=shift-design(p)@beta
        # Estimate coherent drift from successive measurements. Random changes
        # between nearby samples are evidence against a smooth offset in time.
        dt=np.abs(ct[:,None]-ct)
        H=np.exp(-(dt/35e6)**2)
        y=shift[:,0]-np.average(shift[:,0],weights=good)
        T=H-np.eye(len(ct))
        energy=y*good
        spatial=np.mean(h[:,0]**2)
        smooth_drift=max(0.,energy@T@energy/(good@T@good))
        magnitude=spatial if mode=='full' else smooth_drift
        wt=gain*min(3.,magnitude/2.25)
        other=m['motion'][k]-design(x[k])@beta
        if ext:print(user,round(spatial,3),round(smooth_drift,3),round(wt,3))
        K=lambda v,t,o:np.exp((v@p.T-1)/.60**2)+wt*np.exp(-np.abs(t[:,None]-ct)/55e6)+pose*o@h.T/20.
        noise=reg*(1/good[:,None]+(d/110.)**4)
        W=np.stack([np.linalg.solve(K(p,ct,h)+np.diag(noise[:,j]),d[:,j]) for j in (0,1)],1)
        out[k]=ray(to_px(x[k])+K(x[k],m['ts'][k],other)@W)
    return out

if __name__=='__main__':
    import sys
    m=dict(np.load(DEST/'cal_keys.npz'),**np.load(DEST/'shift_keys.npz'))
    v,c=groups(sys.argv[1:] or 'limb adapt support move affine slip wide'.split())
    x=smooth(v,*(m[k] for k in ('user','eye','index','ts')))
    for args in ((),(.55,1.,.5,'full'),(1.,1.,.5),(.55,1.,0.),(.55,2.,1.)):
        s=score(noise(x,c,m,*args,ext=not args),m)
        print(args,round(s['macro'],5),[round(q['mean'],4) for q in s['users'].values()])

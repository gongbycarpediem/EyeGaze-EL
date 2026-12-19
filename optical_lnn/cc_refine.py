"""Continuous, CAL-only sparse regression of residuals. No inferred labels."""
from cc_metric import *
from goal_drift import to_px,axis
from goal_predict import smooth,refine


def inputs(a,optic):
    from goal_train import links
    l,_=links(a)
    motion=(optic[:,:6]+optic[l,:6])/2.
    return dict(motion=motion[a['split']==1],cal_motion=motion[a['cal']])


def calibration(x,cy,m,reg=.45,drift=1.,motion=0.,extended=False):
    u=m['user']
    out=x.copy()
    for user in np.unique(u):
        keep=u==user
        use=m['cal_user']==user
        calxy=m['cal_xy']
        xy=np.unique(calxy[use],axis=0)
        groups=[use&(calxy==pt).all(1) for pt in xy]
        median=lambda v:np.stack([np.median(v[i],axis=0) for i in groups])
        src=unit(median(cy))
        ct=median(m['cal_ts'])
        shift=median(m['cal_motion'])
        # Estimate horizontal drift after removing a linear dependence on gaze.
        design=np.c_[src[:,:2],np.ones(len(src))]
        beta=np.linalg.lstsq(design,shift,rcond=None)[0]
        offset=shift-design@beta
        wt=min(3.,np.mean(offset[:,0]**2)/2.25)*drift
        disp=m['motion'][keep]-np.c_[x[keep,:2],np.ones(keep.sum())]@beta
        K=lambda a,t,h:np.exp((a@src.T-1)/.65**2)+wt*np.exp(-np.abs(t[:,None]-ct)/55e6)+motion*h@offset.T/20.
        d=xy-to_px(src)
        ang=loss(src,ray(xy))
        # CAL movement across frames can reveal tracking failures. Inflate noise
        # in both axes for unstable points, separately per axis for fixed bias.
        spread=np.array([np.median(loss(cy[k],np.tile(s,(k.sum(),1)))) for k,s in zip(groups,src)])
        penalty=reg*(1.+(d/115.)**4+(ang[:,None]/15.)**6+(spread[:,None]/1.3)**4)
        coef=np.stack([np.linalg.solve(K(src,ct,offset)+np.diag(penalty[:,j]),d[:,j]) for j in (0,1)],1)
        out[keep]=ray(to_px(x[keep])+K(x[keep],m['ts'][keep],disp)@coef)
        if extended:print(user,'drift',round(wt,2),'dispersion',spread.round(2))
    return out


def groups(armset,seeds=(7201,7202,7203)):
    files=[DEST/f'{k}_{j}'/'rays.npz' for k in armset for j in seeds]
    arr=[dict(np.load(file)) for file in files]
    return [unit(np.mean([x[k] for x in arr],axis=0)) for k in ('v','c')]


def compare(m,arms):
    v,c=groups(arms)
    x=smooth(v,*(m[k] for k in ('user','eye','index','ts')))
    args=(x,c,m['cal_xy'],m['cal_user'],m['user'])
    r=refine(*args)
    for name,y in [
        ('raw',v),('smooth',x),('spatial',r),('mix',unit(r+axis(*args,m['ts'],m['cal_ts'],.5,90.))),
        ('robust',calibration(x,c,m,extended=True)),
        ('highreg',calibration(x,c,m,1.2)),('pose',calibration(x,c,m,.45,1.,.6)),
        ('strong',calibration(x,c,m,.45,2.))]:
        e=score(y,m)
        print(name,round(e['macro'],4),np.round([r['mean'] for r in e['users'].values()],4),flush=True)


if __name__=='__main__':
    import sys
    if not (DEST/'shift_keys.npz').exists():
        inp=inputs(dict(np.load(DEST/'blind.npz')),np.load(DEST/'val_opt.npy'))
        np.savez_compressed(DEST/'shift_keys.npz',**inp)
    m=dict(np.load(DEST/'cal_keys.npz'),**np.load(DEST/'shift_keys.npz'))
    compare(m,sys.argv[1:] or ['limb','adapt','support','move','affine'])

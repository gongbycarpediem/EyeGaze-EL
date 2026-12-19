"""Vary camera slip and quality of TRAIN calibration data, never screen labels."""
from cc_ellipse import *
from zero_cal import calibrate,describe
from zero_residual import adjust


def simulate(p,count=10):
    a=p.a
    kk=p.k[p.tr]
    ids=np.unique(torch.cat([kk.flatten(),p.link[kk].flatten()]).cpu().numpy())
    assert len(ids)>51001 and not a['split'][ids].any()
    sub={k:v[ids] for k,v in a.items() if k not in ('base','patch')}
    qs,quality=parts({'aux':sub['aux'],'patch':a['patch'][ids]})
    x=np.load(DEST/'train_opt.npy')[ids]
    gen=np.random.default_rng(7713)
    views=[]
    for j in range(count):
        disp=np.zeros((len(ids),2),'f4')
        keep=sub['cal'].copy()
        b=np.zeros((len(ids),17),'f4')
        for u in TRAIN:
            # Interpolate a random translation process, independent of prompt sequence.
            ix=sub['user']==u
            if j%2==0:
                pts=np.unique(sub['xy'][ix&keep],axis=0)
                reject=pts[gen.integers(len(pts))]
                keep[ix&np.all(sub['xy']==reject,axis=1)]=False
            t=p.clock[ids[ix]]*1e-6
            t-=t.min()
            knots=np.arange(0,t.max()+23,22.)
            v=gen.normal(0,4.,(2,len(knots)))
            for e in (0,1):
                k=ix&(sub['eye']==e)
                ts=t[sub['eye'][ix]==e]
                f=v+gen.normal(0,1.5,v.shape)
                delta=np.stack([np.interp(ts,knots,row) for row in f],axis=1)
                disp[k]=delta-np.median(delta[keep[k]],0)
                raw=sub['aux'][k].copy()
                raw[:,:2]+=disp[k]
                m=calibrate(raw[keep[k]],sub['xy'][keep&k])
                b[k]=adjust(describe(raw,m),m)
        q=qs.copy();q[:,:2]+=disp
        # Different sensors partially over- or under-estimate head displacement.
        observed=disp*gen.uniform(.8,1.2)
        aff=x.copy();aff[:,[0,3]]+=observed
        f=dict(sub,cal=keep,base=b,aux=q,shift=sub['shift']+observed[:,None,:])
        g=extra(f,aff)
        diff=(qs[:,:2]-sub['aux'][:,:2])/3
        views.append(cuda(np.c_[g,diff,quality].astype('f4')))
    keys=cuda(ids)
    orig=p.geom[keys].clone()
    def change(ep):
        p.geom[keys]=orig if (ep%4==0) else views[(ep-ep//4-1)%count]
    return change


if __name__=='__main__':
    import sys
    torch.set_num_threads(2)
    a=train_data()
    p=pool(a,ellipse(a,'train'))
    vary=simulate(p)
    models=[fit(p,'slip',i,102,after=vary) for i in (7201,7202,7203)]
    a=val_data()
    validate(models,pool(a,ellipse(a,'val')))

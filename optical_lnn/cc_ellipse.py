"""Robust subpixel limb measurements from eye pixels as features, never labels."""
from cc_affine import *
from zero_data import F


def measure(patch):
    n=len(patch)
    im=patch.float().clamp(max=65)
    low=im[:,11:21,11:21].flatten(1).median(1).values
    bg=im.flatten(1).kthvalue(725,dim=1).values
    thr=low+.42*(bg-low).clamp(14,40)
    angle=cuda(np.linspace(0,2*np.pi,64,endpoint=False,dtype='f4'))
    unit=torch.stack((angle.cos(),angle.sin()),1)
    r=torch.arange(36.,device='cuda')
    g=unit[:,None,:]*r[None,:,None]/32.
    m=F.grid_sample(im[:,None],g[None].expand(n,-1,-1,-1),padding_mode='border',align_corners=False)[:,0]
    m=((thr[:,None,None]-m)/5.).tanh()
    idx=m.cumsum(-1).argmax(-1)
    get=lambda d:m.gather(-1,(idx+d).clamp(0,35)[:,:,None])[:,:,0]
    a,b=get(0),get(1)
    rr=(idx+(a/(a-b+.0001)).clamp(0.,1.))
    w=((get(-1)-get(2))*.75).clamp(0.,1.)*((idx>=5)&(idx<34))
    x,y=(unit[None]*rr[...,None]/20.).unbind(-1)
    design=torch.stack([x*x,2*x*y,y*y,x,y],dim=-1)
    prior=torch.diag(cuda(np.array([.035,.02,.025,.06,.06],dtype='f4')))
    par=cuda(np.array([1.,0.,1.,0.,0.],dtype='f4'))
    ww=w
    norm=rr.clamp(8.,35.)/2.
    for limit in (2.,1.4,.95,.65,.55):
        left=(design*ww[...,None]).transpose(1,2)
        b=torch.linalg.solve_ex(left@design+prior,left.sum(-1)+prior@par)[0]
        res=((design*b[:,None,:]).sum(2)-1)*norm
        ww=w/(1.+(res/limit)**2)
    A,B,C,D,E=b.unbind(-1)
    det=(A*C-B**2).clamp_min(.02)
    x0=(B*E-C*D)/2/det;y0=(B*D-A*E)/2/det
    h=1-(D*x0+E*y0)/2
    radx=(C*h/det).clamp_min(.01).sqrt()
    rady=(A*h/det).clamp_min(.01).sqrt()
    corr=-B/(C*A).clamp_min(.01).sqrt()
    quality=ww.mean(-1)
    ret=torch.stack([20*x0,20*y0,10*radx,10*rady,corr,quality],-1)
    return torch.nan_to_num(ret).cpu().numpy()


def parts(a):
    patch=a['patch']
    est=np.concatenate([measure(cuda(patch[b:b+1024])) for b in range(0,len(patch),1024)])
    q=est[:,5]
    use=(q>.27)&(np.abs(est[:,:2]).max(1)<11)&(est[:,2:4].max(1)<19)&(abs(est[:,4])<1.)
    out=a['aux'].copy()
    out[use,:2]+=est[use,:2]
    out[use,2:5]=est[use,2:5]
    return out,np.where(use,q,0.)


def geom(a,x):
    q,quality=parts(a)
    h=extra(dict(a,aux=q),x)
    diff=q[:,:2]-a['aux'][:,:2]
    return np.c_[h,diff/3.,quality].astype('f4')


def ellipse(a,k):
    file=DEST/f'{k}_ell.npy'
    if file.is_file():return np.load(file)
    x=geom(a,np.load(DEST/f'{k}_opt.npy'))
    np.save(file,x)
    return x


if __name__=='__main__':
    torch.set_num_threads(2)
    a=train_data()
    p=pool(a,ellipse(a,'train'))
    models=[fit(p,'limb',i) for i in [7201,7202,7203]]
    a=val_data()
    validate(models,pool(a,ellipse(a,'val')))

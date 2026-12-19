"""Local affine image registration and corneal-highlight candidates, pixels only."""
from cc_train import *
from zero_data import DATA,F
from goal_motion import filt


def template(x):
    f=filt(x)
    q=f.median(0).values
    h,w=q.shape[-2:]
    y,x=torch.meshgrid(torch.arange(h,device='cuda')-(h-1)/2,torch.arange(w,device='cuda')-(w-1)/2,indexing='ij')
    sx=x/25.;sy=y/25.
    grid=torch.stack([x*2/w,y*2/h],-1)
    basis=torch.stack([torch.ones_like(x),sx,sy])
    dy,dx=torch.gradient(q,dim=(-2,-1))
    D=torch.cat([dx[None]*basis[:,None],dy[None]*basis[:,None]],dim=0).reshape(6,-1)
    w0=torch.sigmoid(((sx/1.)**2+(sy/.54)**2-1.6)*4.)
    w0=w0*.12/(.06+f.var(0).sum(0))
    w0[:4]=w0[-4:]=0;w0[:,:4]=w0[:,-4:]=0
    WD=D*w0.flatten().repeat(2)
    reg=(D*WD).sum(1).mean().clamp_min(.01)*cuda(np.array([.004,.04,.06,.004,.04,.06],'f4'))
    mat=torch.linalg.inv(WD@D.T+torch.diag(reg))
    return q,grid,basis.flatten(1),WD.T@mat,torch.diag(reg)@mat


def align(im,shift,tm):
    ref,grid,basis,j,reg=tm
    gx=filt(im)
    num,_,h,w=gx.shape
    d=gx.new_zeros(num,6)
    d[:,[0,3]]=shift/4.
    norm=gx.new_tensor([2/w,2/h])
    for _ in range(6):
        dm=(d.reshape(-1,2,3)@basis).transpose(1,2).reshape(-1,h,w,2)
        src=F.grid_sample(gx,grid+dm*norm,align_corners=False,padding_mode='border')
        r=(ref-src).clamp(-.45,.45)
        d=d+(r.flatten(1)@j-d@reg).clamp(-1.,1.)
    return 4*d


def glints(image,spot):
    # At half resolution isolated hot pixels become faint.
    t=F.avg_pool2d(image[:,None].float(),2)[:,0]
    x=cuda(np.arange(173,dtype='f4'))[None,None,:]*2+.5-spot[:,0,None,None]
    y=cuda(np.arange(130,dtype='f4'))[None,:,None]*2+.5-spot[:,1,None,None]
    f=(t-130.).clamp_min(0.)*torch.exp(-((x/50.)**2+(y/55.)**2)**2)
    blob=F.avg_pool2d(f[:,None],3,1,1)[:,0]
    cols=[]
    for i in range(2):
        val,k=blob.flatten(1).max(1)
        cx=(k%173)*2+.5-spot[:,0];cy=(k//173)*2+.5-spot[:,1]
        dis=(x-cx[:,None,None])**2+(y-cy[:,None,None])**2
        wt=f*(dis<30)
        norm=wt.sum((1,2)).clamp_min(1.)
        valid=(val>4.)
        cols.extend([(wt*x).sum((1,2))/norm*valid,(wt*y).sum((1,2))/norm*valid,val])
        blob=blob.masked_fill(dis<121,0.)
    return torch.stack(cols,dim=1)


def calc(a):
    out=np.zeros((len(a['aux']),12),'f4')
    for u in np.unique(a['user']):
        check()
        for e in (0,1):
            stream=f'user{u}_eye{e}'
            ids=np.where((a['user']==u)&(a['eye']==e))[0]
            with np.load(DATA/'full_training'/f'{stream}.npz') as z:
                rows=np.searchsorted(z['index'],a['index'][ids])
                np.testing.assert_array_equal(z['index'][rows],a['index'][ids])
            im=np.load(DATA/'full_images'/f'{stream}.npy',mmap_mode='r')
            t=template(cuda(im[rows[a['cal'][ids]]]))
            for lo in range(0,len(ids),192):
                i=ids[lo:lo+192]
                pixels=cuda(im[rows[lo:lo+192]])
                q=align(pixels,cuda(a['shift'][i,0]),t)
                gl=glints(pixels,cuda(a['aux'][i,:2]))
                out[i]=torch.cat([q,gl],dim=-1).cpu().numpy()
        print('optic',u,np.round(out[ids,:6].std(0),1),round(float((out[ids,8]>4).mean()),3),flush=True)
    assert np.isfinite(out).all()
    return out


if __name__=='__main__':
    torch.set_num_threads(2)
    for a,key in [(train_data(),'train'),(val_data(),'val')]:
        np.save(DEST/f'{key}_opt.npy',calc(a))

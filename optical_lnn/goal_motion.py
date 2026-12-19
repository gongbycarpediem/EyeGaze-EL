"""Measure image shifts against CAL backgrounds; each frame is independent."""
from zero_data import *
from goal_train import G


def filt(x):
    x=F.avg_pool2d(x[:,None,:,:344].float().clamp(0,110),4)
    x=F.avg_pool2d(x,3,1,1,count_include_pad=False)
    dx=x[:,:,1:-1,2:]-x[:,:,1:-1,:-2]
    dy=x[:,:,2:,1:-1]-x[:,:,:-2,1:-1]
    return torch.cat([dx,dy],1)/(dx*dx+dy*dy+10.).sqrt()


def templates(img):
    ref=filt(img)
    mean=ref.mean(0)
    margin=6
    h,w=mean.shape[-2:]
    y,x=torch.meshgrid(torch.arange(h,device='cuda')-h/2,torch.arange(w,device='cuda')-w/2,indexing='ij')
    rel=(mean.square().sum(0)+.1)/(ref.var(0).sum(0)+.09)
    base=rel.sqrt()*torch.sigmoid((x/25.)**2*3.5+(y/14.)**2*3.5-5.)
    base[:margin]=base[-margin:]=0
    base[:,:margin]=base[:,-margin:]=0
    weight=torch.stack([base,base*torch.sigmoid(y/2)],0)
    a=torch.cat([2*weight[:,None]*mean,-weight[:,None]],dim=1)
    ds=torch.arange(-margin,margin+1,device='cuda')
    offset=torch.cartesian_prod(ds,ds).float()
    # Efficient template matrix for weighted translation least squares in each region.
    stack=[]
    for i,j in offset.int().tolist():
        stack.append(torch.roll(a,(i,j),dims=(-2,-1)))
    mat=torch.stack(stack,dim=1).flatten(0,1).flatten(1)
    return mat,offset


def motion(im,m):
    mat,off=m
    f=filt(im)
    b=torch.cat([f,f.square().sum(1,keepdim=True)],1)
    sim=(b.flatten(1)@mat.T).reshape(len(im),2,-1)
    # Only a weak quadratic penalty, to stabilize near-textureless backgrounds.
    sim=sim-.50*off.square().sum(1)
    best=sim.argmax(2)
    shift=off[best].clone()
    for axis,step in ((0,13),(1,1)):
        v=lambda idx:sim.gather(-1,idx.clamp(0,168)[:,:,None]).squeeze(-1)
        minus,zero,plus=(v(best+k*step) for k in (-1,0,1))
        sub=.5*(plus-minus)/(2*zero-minus-plus).clamp_min(.01)
        shift[:,:,axis]+=sub.clamp(-.5,.5)*(abs(shift[:,:,axis])<6)
    return (4*shift.flip(-1)).cpu().numpy()


def stream(im,ids,cal):
    cuda=lambda v:torch.as_tensor(np.ascontiguousarray(v),device='cuda')
    m=templates(cuda(im[ids[cal]]))
    return np.concatenate([motion(cuda(im[ids[b:b+256]]),m) for b in range(0,len(ids),256)])


def main():
    a=dict(np.load(OUT/'raw.npz'))
    shifts=np.zeros((len(a['index']),2,2),'f4')
    for u in TRAIN+VAL:
        for side in (0,1):
            check()
            key=f'user{u}_eye{side}'
            sel=np.where((a['user']==u)&(a['eye']==side))[0]
            with np.load(DATA/'full_training'/(key+'.npz')) as z:
                ids=np.searchsorted(z['index'],a['index'][sel])
                np.testing.assert_array_equal(z['index'][ids],a['index'][sel])
            im=np.load(DATA/'full_images'/(key+'.npy'),mmap_mode='r')
            shifts[sel]=stream(im,ids,a['cal'][sel])
            print(key,shifts[sel].std(0).round(2).ravel(),flush=True)
    np.save(G/'shifts.npy',shifts)
    save(G/'motion.json',dict(code=digest(__file__),data=digest(G/'shifts.npy'),raw=digest(OUT/'raw.npz')))


if __name__=='__main__':main()

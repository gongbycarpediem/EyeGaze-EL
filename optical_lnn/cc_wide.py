"""Wider 160x160 anatomical context, sampled relative to observed dark center."""
from cc_ellipse import *
from zero_data import DATA


def context(a):
    out=np.empty_like(a['patch'])
    y,x=torch.meshgrid(*([torch.arange(32,device='cuda')-15.5]*2),indexing='ij')
    view=torch.stack([x,y],dim=-1)*5
    for u in np.unique(a['user']):
        for j in (0,1):
            check()
            sel=np.where((a['user']==u)&(a['eye']==j))[0]
            name=f'user{u}_eye{j}'
            with np.load(DATA/'full_training'/(name+'.npz')) as z:
                ix=np.searchsorted(z['index'],a['index'][sel])
                assert np.array_equal(a['index'][sel],z['index'][ix])
            arr=np.load(DATA/'full_images'/(name+'.npy'),mmap_mode='r')
            for b in range(0,len(sel),256):
                rows=sel[b:b+256]
                im=cuda(arr[ix[b:b+256]]).float()[:,None,:,:344].clamp(0,110)
                im=F.avg_pool2d(im,4)
                coord=cuda(a['aux'][rows,:2])
                xy=(coord[:,None,None,:]+view+.5)*im.new_tensor([2./344,2./260])-1
                crop=F.grid_sample(im,xy,padding_mode='border',align_corners=False)[:,0]
                out[rows]=crop.round().clamp(0,255).to(torch.uint8).cpu().numpy()
    return out


def setup(a,k):
    xp=DEST/f'{k}_wide.npy'
    if not xp.exists():np.save(xp,context(a))
    p=pool(a,ellipse(a,k))
    p.patch=cuda(np.load(xp))
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    p=setup(train_data(),'train')
    net=[fit(p,'wide',seed,68) for seed in (7201,7202,7203)]
    validate(net,setup(val_data(),'val'))

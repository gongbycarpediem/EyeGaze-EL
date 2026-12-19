"""Rebuild training-only optical measurements from the 36 native training streams."""
import sys
from fs_source import *
from zero_data import locate,torch
from goal_motion import templates,motion
from zero_cal import calibrate,describe
from zero_residual import adjust
from cc_optical import calc
from cc_ellipse import geom
from cc_wide import context

def features(a):
    mixed={k:[] for k in ('aux','patch','shift','base')}
    for u in TRAIN:
        for e in (0,1):
            sel=np.where((a['user']==u)&(a['eye']==e))[0]
            cal=a['cal'][sel]
            path,_,_=stream(u,e)
            with np.load(path) as src:
                ids=np.searchsorted(src['index'],a['index'][sel])
                np.testing.assert_array_equal(src['index'][ids],a['index'][sel])
            img=np.load(RAW/'full_images'/f'user{u}_eye{e}.npy',mmap_mode='r')
            gpu=lambda rows:torch.as_tensor(img[rows],device='cuda')
            ref=templates(gpu(ids[cal]))
            parts=[]
            for j in range(0,len(ids),256):
                im=gpu(ids[j:j+256])
                aux,patch=locate(im)
                parts.append((aux.cpu().numpy(),patch.cpu().numpy(),motion(im,ref)))
            aux,patch,signal=map(np.concatenate,zip(*parts))
            system=calibrate(aux[cal],a['xy'][sel][cal])
            base=adjust(describe(aux,system),system)
            for k,x in zip(mixed,(aux,patch,signal,base)):mixed[k].append(x)
        print('read training user',u,flush=True)
    a.update({k:np.concatenate(parts)for k,parts in mixed.items()})
    return a

def main(build):
    torch.set_num_threads(2)
    a=features(labels('train'))
    folder=HERE/'continuous';folder.mkdir(exist_ok=True)
    info={}
    for name,action in (('train_ell',lambda:geom(a,calc(a))),('train_wide',lambda:context(a))):
        a0=action()
        f=folder/(name+'.npy')
        if build:
            with f.open('xb') as out:np.save(out,a0)
        old=np.load(f,mmap_mode='r')
        assert a0.shape==old.shape
        err=0.
        for b in range(0,len(old),10000):
            x,y=a0[b:b+10000],old[b:b+10000]
            err=max(err,float(abs(x.astype('f8')-y).max()))
        info[name]=dict(shape=list(old.shape),max_diff=err,sha=sha(f))
        print(name,info[name],flush=True)
        if err>1e-4:raise ValueError(name+' mismatch')
    (RUN/'training_features.json').write_text(json.dumps(info,indent=2))

if __name__=='__main__':main('--build' in sys.argv)

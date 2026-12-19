"""Extract 32x32 optical patches at the frozen predicted centers. No TEST paths."""
import msvcrt
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from optical_data import Data, SOURCE, TRAIN, VAL, digest, HASHES
from fit_optical import HERE, save
from liquid_optical import IMAGE_SHA
import run_optical_queue as policy

OUT = HERE / "native_runs"
CACHE = HERE / "native_cache"


def area(n,m):
    lo = torch.arange(m,device="cuda")[:,None] * (n/m)
    idx = torch.arange(n,device="cuda")[None,:]
    return (torch.minimum(lo+n/m,idx+1) - torch.maximum(lo,idx)).clamp_min(0.)*(m/n)


@torch.no_grad()
def local32(images,xy):
    # Same field of view for both input resolutions. Supersample, then box filter.
    offset=(torch.arange(64,device="cuda")-31.5)*.25
    v,u=torch.meshgrid(offset,offset,indexing="ij")
    center=(xy+.5)/xy.new_tensor([346.,260.])
    grid=2*(center[:,None,None,:]+torch.stack([u/96.,v/64.],-1))-1
    p=F.grid_sample(images.float()/255.,grid,mode="bilinear",padding_mode="border",align_corners=False)
    p=F.avg_pool2d(p,2).flatten(1)
    sd,mean=torch.std_mean(p,dim=1,unbiased=False,keepdim=True)
    return ((p-mean)/sd.clamp_min(.03)).clamp(-5,5).half()


def prepare():
    policy.DEST=OUT
    policy.check_pause()
    torch.set_num_threads(2)
    d=Data(SOURCE.resolve())
    assert digest(SOURCE/"data/images96.npy")==IMAGE_SHA
    small=np.load(SOURCE/"data/images96.npy",mmap_mode="r")
    old=SOURCE.parent/"Eye_gaze_v0.9.499"/"data"
    y=d.y
    ah,aw=area(260,64),area(346,96)
    xy=d.x[:,48:50].cuda()
    arrays={k:np.lib.format.open_memmap(CACHE/(k+".npy"),mode="w+",dtype="float16",
                                        shape=(len(d.x),1024)) for k in ("low","native")}
    visited=np.zeros(len(xy),np.int8)
    streams=[]
    for user in TRAIN+VAL:
        for eye in (0,1):
            policy.check_pause()
            name=f"user{user}_eye{eye}"
            pos=torch.where((y["user"]==user)&(y["eye"]==eye))[0].numpy()
            with np.load(old/"full_training"/(name+".npz")) as z:
                role=z["subject_role"]
                ids=np.flatnonzero((role==("train" if user in TRAIN else "validation")) &
                                   z.get("source_readable",np.ones(len(role),bool)))
                assert len(ids)==len(pos) and np.array_equal(y["timestamp"][pos],z["timestamp_us"][ids])
                assert np.array_equal(y["index"][pos],z["index"][ids])
            full=np.load(old/"full_images"/(name+".npy"),mmap_mode="r")
            assert full.shape==(len(role),260,346) and full.dtype==np.uint8
            difference=0.
            for j in range(0,len(ids),256):
                sel=pos[j:j+256]
                hi=torch.from_numpy(full[ids[j:j+256]]).cuda().unsqueeze(1)
                lo=torch.from_numpy(small[sel]).cuda()
                # Verify paired pixels as well as the external stream metadata.
                diff = (ah@hi[0,0].float()@aw.T - lo[0,0]).abs().mean().item()
                if diff>.55:
                    raise ValueError(f"Unmatched optical images at {name}, {j}: {diff}")
                difference=max(diff,difference)
                center=xy[torch.from_numpy(sel).cuda()]
                for mode,img in (("low",lo),("native",hi)):
                    arrays[mode][sel]=local32(img,center).cpu().numpy()
                visited[sel]+=1
            streams.append(dict(user=user,eye=eye,n=len(ids),max_sampled_resize_mae=difference))
            print(name,len(ids),difference,flush=True)
    assert np.all(visited==1)
    for cache in arrays.values():
        cache.flush()
    save(CACHE/"complete.json",dict(test_opened=False,streams=streams,frames=len(d.x),
         keys_sha256=HASHES["data/targets.npz"],image_sha256=IMAGE_SHA,code=digest(__file__),
         cache_sha256={k:digest(CACHE/(k+".npy")) for k in arrays}))


if __name__=="__main__":
    CACHE.mkdir(exist_ok=True)
    with (CACHE/"cache.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if not (CACHE/"complete.json").is_file():
            prepare()

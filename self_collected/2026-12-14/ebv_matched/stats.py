import numpy as np,csv
from pathlib import Path
D=Path(__file__).parent
d=np.load(D/'labels.npz')
local=np.load(D.parent/'filtered.npz')
r=local['I']
out=[]
for mode,x,mask,y in [
    ('self',local['X'],(r<=23)|((r>=28)&(r<=31)),local['Y']),
    ('matched',np.load(D/'matched.npy',mmap_mode='r'),d['train'],d['Y']),
    ('fullrate',np.load(D/'fullrate.npy',mmap_mode='r'),d['train'],d['Y'])]:
    counts=[]
    for a in range(0,len(x),4096):
        q=x[a:a+4096][mask[a:a+4096]]
        if not len(q):continue
        assert np.all(q[:,:2]<=q[:,2:])
        counts.append(np.c_[q[:,:2].sum((1,2,3)),q[:,2:].sum((1,2,3)),(q[:,:2].sum(1)>0).sum((1,2))])
    v=np.concatenate(counts)
    for k,arr in zip(['events80','events320','active_cells80','x','y'],[*v.T,*y[mask].T]):
        a,b,c=np.percentile(arr,[10,50,90])
        out.append(dict(mode=mode,n=len(v),metric=k,p10=a,median=b,p90=c,mean=arr.mean()))
with open(D/'data_stats.csv','w',newline='') as fp:
    w=csv.DictWriter(fp,fieldnames=out[0]);w.writeheader();w.writerows(out)
print((D/'data_stats.csv').read_text())

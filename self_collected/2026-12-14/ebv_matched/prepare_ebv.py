"""Create EBV event-only samples on the self-capture input grid. No optical frames."""
from pathlib import Path
import json,csv,os
import numpy as np
HERE=Path(__file__).resolve().parent
import sys
sys.path.append(str(HERE.parent))
from project_paths import RESEARCH as BASE
TRAIN=[1,*range(4,21)]
VAL=[2,21,22,23]
DT=np.dtype([('p','u1'),('y','<u2'),('x','<u2'),('t','<u4')])
def stream(u,eye):
    p=BASE/f'Eye_gaze_v0.9.499/data/full_training/user{u}_eye{eye}'
    m=json.loads(p.with_suffix('.json').read_text(encoding='utf-8'))
    with np.load(p.with_suffix('.npz')) as a:
        t=a['timestamp_us'].astype('i8')
        role=a['subject_role'];use=role==('train' if u in TRAIN else 'validation')
        c=a['geometry_native'][:,:2].astype(float)
        ok=(a['quality_label']==0)&a['quality_valid']&np.isfinite(c).all(1)&a.get('source_readable',True)
    ev=np.memmap(m['raw_event_file'],mode='r',dtype=DT,shape=(m['raw_events'],))
    assert np.all(np.diff(t)>0)
    start=np.maximum.accumulate(np.where(np.r_[True,role[1:]!=role[:-1]],t,0))
    keep=use&ok&(t>=np.maximum(start,int(ev['t'][0]))+320000)&(t<=int(ev['t'][-1]))
    y=((c+.5)*[128/346,128/260]-.5).astype('f')
    keep&=((y>=0)&(y<128)).all(1)
    return ev,t[keep],y[keep],np.flatnonzero(keep),int(use.sum())

def sampled(code,edges,cap,rng):
    # Four non-overlapping historical 80-ms bins. If dense, draw one event
    # uniformly from each equal fractional interval of the sorted index list.
    n=len(edges)
    counts=np.diff(edges,axis=1).ravel()
    m=np.minimum(counts,rng.choice(cap,len(counts)))
    blocks=np.repeat(np.arange(len(m)),m)
    j=np.arange(len(blocks))-(np.cumsum(m)-m)[blocks]
    left=j*counts[blocks]//m[blocks]
    right=(j+1)*counts[blocks]//m[blocks]
    loc=left+(rng.random(len(j))*(right-left)).astype(np.int64)
    assert np.all((blocks[1:]!=blocks[:-1])|(loc[1:]>loc[:-1]))
    assert np.all(loc>=0) and np.all(loc<counts[blocks])
    chosen=code[edges[:,:-1].ravel()[blocks]+loc]
    full=(blocks//4)*2048+chosen
    short=np.bincount(full[blocks%4==3],minlength=n*2048).reshape(n,2,32,32)
    long=np.bincount(full,minlength=n*2048).reshape(n,2,32,32)
    assert np.array_equal(short.sum((1,2,3)),m.reshape(-1,4)[:,3])
    assert np.all(short<=long)
    return np.concatenate((short,long),1).clip(0,255).astype('u1')

def main():
    d=np.load(HERE.parent/'filtered.npz')
    s=d['I']; use=(s<=23)|((s>=28)&(s<=31))
    assert use.sum()==30922
    cap=d['X'][use,:2].sum((1,2,3),dtype=np.int64)
    rng=np.random.default_rng(42)
    sets=[(u,eye) for u in TRAIN+VAL for eye in (0,1)]
    lengths=[len(stream(*key)[1]) for key in sets]
    print('Total',sum(lengths),'cap distribution',np.percentile(cap,[10,50,90]),flush=True)
    caches={label:np.lib.format.open_memmap(HERE/(label+'.tmp.npy'),mode='w+',dtype='u1',shape=(sum(lengths),4,32,32)) for label in ('matched','fullrate')}
    meta=[];rows=[];count=0
    for (u,eye),n in zip(sets,lengths):
        ev,t,y,oldid,nrole=stream(u,eye)
        assert len(t)==n and n>0
        ticks=ev['t']
        assert np.all(ticks[1:]>=ticks[:-1])
        edges=np.searchsorted(ticks,t[:,None]-np.arange(4,-1,-1)[None,:]*80000,side='right')
        # Same pixel-center transform for label and event position, with spatial pooling.
        def axis(a,lim):
            assert a.max()<lim
            return ((a.astype('i4')*2+1)*64//lim)//4
        assert ev['p'].max()==1
        code=(ev['p'].astype('i4')*1024+axis(ev['y'],260)*32+axis(ev['x'],346)).astype('i8')
        dense=np.empty((n,4,32,32),dtype='u1')
        for i,edge in enumerate(edges):
            for start,ch in ((3,0),(0,2)):
                bins=np.bincount(code[edge[start]:edge[-1]],minlength=2048)
                dense[i,ch:ch+2]=bins.clip(0,255).reshape(2,32,32)
        sparse=sampled(code,edges,cap,rng)
        assert np.all(sparse<=dense)
        for k in (0,n//2,n-1):
            sl=slice(edges[k,0],edges[k,-1]);ts=ticks[sl]
            assert np.all((ts<=t[k])&(ts>t[k]-320000))
            if len(ts):
                a=ev[sl]
                grid=np.floor((np.c_[a['x'],a['y']].astype(float)+.5)*[128/346,128/260]).astype('i4')//4
                np.testing.assert_array_equal(a['p'].astype('i4')*1024+grid[:,1]*32+grid[:,0],code[sl])
        caches['matched'][count:count+n]=sparse
        caches['fullrate'][count:count+n]=dense
        count+=n
        meta.append(np.c_[np.full(n,u),np.full(n,eye),oldid,t,y])
        rows.append(dict(user=u,eye=eye,role='train' if u in TRAIN else 'val',raw_events=len(ev),role_queries=nrole,used=n,
                  raw_med80=np.median(edges[:,4]-edges[:,3]),matched_med80=np.median(sparse[:,:2].sum((1,2,3)))))
        del code,ticks,ev,dense,sparse
        print('user',u,'eye',eye,n,'points',count,'/',sum(lengths),flush=True)
    assert count==sum(lengths)
    for v in caches.values():v.flush()
    del v,caches
    for key in ('matched','fullrate'):(HERE/(key+'.tmp.npy')).replace(HERE/(key+'.npy'))
    m=np.concatenate(meta)
    np.savez(HERE/'labels.npz',user=m[:,0].astype('i4'),eye=m[:,1].astype('i4'),idx=m[:,2].astype('i4'),t=m[:,3].astype('i8'),Y=m[:,4:].astype('f'),train=np.isin(m[:,0],TRAIN))
    with (HERE/'streams.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('DONE',np.isin(m[:,0],TRAIN).sum(),'training',np.isin(m[:,0],VAL).sum(),'validation')
if __name__=='__main__':main()

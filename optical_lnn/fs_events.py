"""Causal EBV event accumulation. No quality filter and no screen coordinates."""
from fs_source import *

T=np.dtype([('p','u1'),('y','<u2'),('x','<u2'),('t','<u4')])
H=12;W=16;L=H*W*2

def build(u,e,save=True):
    index,folder,meta=stream(u,e)
    with np.load(index) as d:
        t=d['timestamp_us'].astype('i8')
        ix=d['index']
        role=d['subject_role']
        ok=d.get('source_readable',np.ones(len(ix),bool))
    assert np.all(np.diff(t)>0)
    path=folder/'events.aerdat'
    n,trailing=divmod(path.stat().st_size,9)
    assert n==meta['raw_events']
    a=np.memmap(path,dtype=T,mode='r',shape=(n,))
    v=np.zeros((len(t),L),np.int32)
    later=0
    for batch in range(0,n,750000):
        k=a[batch:batch+750000]
        assert k['p'].max()<=1 and k['y'].max()<260 and k['x'].max()<346
        slot=np.searchsorted(t,k['t'].astype('i8'),'left')
        col=(k['p'].astype('i4')*H+k['y']*H//260)*W+k['x']*W//346
        later+=int((slot==len(t)).sum())
        use=slot<len(t)
        if not use.all():slot,col=slot[use],col[use]
        if not len(slot):continue
        begin=int(slot.min());end=1+int(slot.max())
        h=np.bincount((slot-begin)*L+col,minlength=(end-begin)*L)
        v[begin:end]+=h.reshape(-1,L).astype('i4')
    assert v.sum()+later==n
    result=dict(user=u,eye=e,parsed=n,after_last_frame=later,trailing_bytes=trailing,
                unreadable_frame=int(v[~ok].sum()),roles={s:int(v[(role==s)&ok].sum()) for s in np.unique(role)},
                counts_sha=hashlib.sha256(v.tobytes()).hexdigest(),native_sha=sha(path))
    assert sum(result['roles'].values())+result['unreadable_frame']+later==n
    if save:
        dest=RUN/'events';dest.mkdir(exist_ok=True)
        np.savez(dest/f'{u}_{e}.npz',index=ix,value=v)
    print(u,e,n,flush=True)
    return result,ix,v

if __name__=='__main__':
    result=[]
    for u in TRAIN+VALID:
        for e in (0,1):result.append(build(u,e)[0])
    (RUN/'event_sources.json').write_text(json.dumps(result,indent=2))

"""Recreate the native F500 fine signed IF-SSM state for 128x128 raw spikes."""
import os, sys, zipfile, csv, json, hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
os.environ['NUMBA_CACHE_DIR']=str(HERE/'numba')
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
sys.path.append(str(ROOT))
from project_paths import RESEARCH
sys.path.insert(0,str(RESEARCH/'Eye_gaze_v0.9.500'))
import common
from fine_signed_state import extract, DT
import numpy as np

def main():
    z=zipfile.ZipFile(ROOT/'archives/success.zip')
    data=np.load(ROOT/'inputs.npz')
    ids,t=data['I'],data['T']
    assert np.array_equal(np.unique(ids),np.arange(1,41)) and len(ids)==43248
    dest=HERE/'state16.npy'
    state=np.lib.format.open_memmap(HERE/'state.tmp.npy',mode='w+',dtype=np.float16,shape=(len(ids),32,48,20))
    rows=[]
    for rec in range(1,41):
        use=np.where(ids==rec)[0]
        u=t[use].astype(np.int64)
        assert np.all(np.diff(u)>0)
        ts,x,y,f=np.loadtxt(z.open(f'success/record_{rec:03}/events.csv'),delimiter=',',skiprows=1,usecols=(1,3,4,5),dtype=np.int64).T
        assert np.all(np.diff(ts)>=0) and ts[-1]<2**32 and set(f)=={0,1}
        good=~(((x==97)&(y==79))|((x==53)&(y==57)))
        ev=np.empty(good.sum(),dtype=DT)
        ev['p']=f[good];ev['t']=ts[good]
        # Match the original encoder's integer grid assignment at each new pixel center.
        for key,q,native,grid in [('x',x,346,96),('y',y,260,64)]:
            cell=np.floor((q[good]+.5)*grid/128).astype('i8')
            ev[key]=np.floor((cell+.5)*native/grid).astype('i8')
            np.testing.assert_array_equal(ev[key].astype('i8')*grid//native,cell)
        # Separate calls reset at recording boundaries. Keep the pre-roll events and
        # all unlabeled intervals, with no resets from validity or model output.
        out,num,pulses,skipped=extract(ev,u,np.zeros(len(u),dtype=np.bool_))
        assert skipped==0 and num==np.searchsorted(ev['t'],u[-1],'right') and np.isfinite(out).all()
        # Removing all future events and other queries must leave this prediction input unchanged.
        j=len(u)//2
        check=extract(ev[ev['t']<=u[j]],u[j:j+1],np.zeros(1,dtype=np.bool_))[0]
        np.testing.assert_array_equal(out[j],check[0])
        state[use]=out
        assert np.isfinite(state[use]).all()
        rows.append(dict(record=rec,queries=len(u),raw=len(ts),after_mask=len(ev),consumed=int(num),pulses=int(pulses)))
        if rec%5==0:print(rec,rows[-1],flush=True)
        del out
    state.flush();del state
    (HERE/'state.tmp.npy').replace(dest)
    with open(HERE/'encoding.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print({k:sum(x[k] for x in rows) for k in rows[0] if k!='record'},flush=True)
if __name__=='__main__':main()

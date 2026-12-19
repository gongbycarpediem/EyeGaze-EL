"""Asynchronous local IF -> continuous-time SSM. No time/count framing.

Each raw event addresses one of 32x48x2 IF neurons. Four unit inputs emit
one spike with subtractive reset; that spike drives two local exponential
SSM states. Queries observe decayed state without changing it. Spatial
quantization remains explicit; state snapshots are cached for readout fitting,
not fed back as event frames. No optical inputs or label-based resets.
"""
import os
from pathlib import Path
os.environ.setdefault('NUMBA_CACHE_DIR',str(Path(__file__).resolve().parent/'data/numba_cache'))
from common import *
from numba import njit

HEIGHT=32;WIDTH=48;TAUS=np.array([.005,.04],np.float64)
DT=np.dtype([('p','u1'),('y','<u2'),('x','<u2'),('t','<u4')])

@njit(cache=True,nogil=True)
def advance(events,begin,end,membrane,state,last):
    spikes=0
    for i in range(begin,end):
        event=events[i];p=int(event['p']);y=min(HEIGHT-1,int(event['y'])*HEIGHT//260);x=min(WIDTH-1,int(event['x'])*WIDTH//346)
        membrane[p,y,x]+=1
        if membrane[p,y,x]>=4:
            membrane[p,y,x]-=4;spikes+=1;t=int(event['t'])
            dt=max(0,t-last[p,y,x])*1e-6
            for k in range(2):state[k,p,y,x]=state[k,p,y,x]*np.exp(-dt/TAUS[k])+1.
            last[p,y,x]=t
    return spikes

@njit(cache=True,nogil=True)
def observe(t,membrane,state,last):
    out=np.empty((HEIGHT,WIDTH,6),np.float32)
    for y in range(HEIGHT):
        for x in range(WIDTH):
            for p in range(2):
                dt=max(0,t-last[p,y,x])*1e-6
                for k in range(2):out[y,x,3*p+k]=np.log1p(state[k,p,y,x]*np.exp(-dt/TAUS[k]))
                out[y,x,3*p+2]=membrane[p,y,x]/4.
    return out

@njit(cache=True,nogil=True)
def extract(events,queries,reset):
    membrane=np.zeros((2,HEIGHT,WIDTH),np.int32);state=np.zeros((2,2,HEIGHT,WIDTH),np.float64)
    last=np.zeros((2,HEIGHT,WIDTH),np.int64);out=np.empty((len(queries),HEIGHT,WIDTH,6),np.float32)
    cursor=0;spikes=0;skipped=0
    for j in range(len(queries)):
        if reset[j]:
            membrane[:]=0;state[:]=0;last[:]=queries[j]
            while cursor<len(events) and events[cursor]['t']<queries[j]:cursor+=1;skipped+=1
        end=cursor
        while end<len(events) and events[end]['t']<=queries[j]:end+=1
        spikes+=advance(events,cursor,end,membrane,state,last);cursor=end
        out[j]=observe(queries[j],membrane,state,last)
    return out,cursor,spikes,skipped

"""64x96 asynchronous shared signed IF; 2x2 spatial cells packed without framing."""
from local_event_state import njit,DT
from signed_event_state import TAUS
import numpy as np

@njit(cache=True,nogil=True)
def extract(events,queries,reset):
    mem=np.zeros((64,96),np.int32);state=np.zeros((4,64,96),np.float64)
    last=np.zeros((64,96),np.int64)
    output=np.empty((len(queries),32,48,20),np.float32);cursor=pulses=skipped=0
    for j in range(len(queries)):
        if reset[j]:
            mem[:]=0;state[:]=0;last[:]=queries[j]
            while cursor<len(events) and events[cursor]['t']<queries[j]:cursor+=1;skipped+=1
        while cursor<len(events) and events[cursor]['t']<=queries[j]:
            e=events[cursor];y=min(63,int(e['y'])*64//260);x=min(95,int(e['x'])*96//346)
            mem[y,x]+=2*int(e['p'])-1
            sign=1 if mem[y,x]>=4 else (-1 if mem[y,x]<=-4 else 0)
            if sign:
                mem[y,x]-=4*sign;pulses+=1;t=int(e['t']);dt=max(0,t-last[y,x])*1e-6
                for k in range(3):state[k,y,x]=state[k,y,x]*np.exp(-dt/TAUS[k])+sign
                state[3,y,x]=state[3,y,x]*np.exp(-dt/.04)+1;last[y,x]=t
            cursor+=1
        for y in range(64):
            for x in range(96):
                dt=max(0,queries[j]-last[y,x])*1e-6;slot=((y%2)*2+x%2)*5
                for k in range(3):output[j,y//2,x//2,slot+k]=np.arcsinh(state[k,y,x]*np.exp(-dt/TAUS[k]))
                output[j,y//2,x//2,slot+3]=mem[y,x]/4.
                output[j,y//2,x//2,slot+4]=np.log1p(state[3,y,x]*np.exp(-dt/.04))
    return output,cursor,pulses,skipped

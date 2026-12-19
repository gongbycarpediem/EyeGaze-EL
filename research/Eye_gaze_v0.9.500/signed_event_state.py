"""Signed IF pulses drive local leaky and integrating SSM states.

No optical initialization: the integrator is relative signed event change,
not recovered absolute intensity. Spatial address quantization is explicit.
"""
from local_event_state import njit,DT,HEIGHT,WIDTH
import numpy as np
TAUS=np.array([.005,.04,.5],np.float64)

@njit(cache=True,nogil=True)
def advance(events,begin,end,membrane,state,last,total):
    pulses=0
    for i in range(begin,end):
        e=events[i];y=min(HEIGHT-1,int(e['y'])*HEIGHT//260);x=min(WIDTH-1,int(e['x'])*WIDTH//346)
        membrane[y,x]+=2*int(e['p'])-1
        sign=1 if membrane[y,x]>=4 else (-1 if membrane[y,x]<=-4 else 0)
        if sign:
            membrane[y,x]-=4*sign;total[y,x]+=sign;pulses+=1
            t=int(e['t']);dt=max(0,t-last[y,x])*1e-6
            for k in range(3):state[k,y,x]=state[k,y,x]*np.exp(-dt/TAUS[k])+sign
            state[3,y,x]=state[3,y,x]*np.exp(-dt/.04)+1
            last[y,x]=t
    return pulses

@njit(cache=True,nogil=True)
def observe(t,membrane,state,last,total):
    output=np.empty((HEIGHT,WIDTH,6),np.float32)
    for y in range(HEIGHT):
        for x in range(WIDTH):
            dt=max(0,t-last[y,x])*1e-6
            for k in range(3):output[y,x,k]=np.arcsinh(state[k,y,x]*np.exp(-dt/TAUS[k]))
            output[y,x,3]=np.arcsinh(total[y,x]+membrane[y,x]/4.)
            output[y,x,4]=membrane[y,x]/4.
            output[y,x,5]=np.log1p(state[3,y,x]*np.exp(-dt/.04))
    return output

@njit(cache=True,nogil=True)
def extract(events,queries,reset):
    membrane=np.zeros((HEIGHT,WIDTH),np.int32);state=np.zeros((4,HEIGHT,WIDTH),np.float64)
    last=np.zeros((HEIGHT,WIDTH),np.int64);total=np.zeros((HEIGHT,WIDTH),np.int64)
    output=np.empty((len(queries),HEIGHT,WIDTH,6),np.float32);cursor=pulses=skipped=0
    for j in range(len(queries)):
        if reset[j]:
            membrane[:]=0;state[:]=0;total[:]=0;last[:]=queries[j]
            while cursor<len(events) and events[cursor]['t']<queries[j]:cursor+=1;skipped+=1
        end=cursor
        while end<len(events) and events[end]['t']<=queries[j]:end+=1
        pulses+=advance(events,cursor,end,membrane,state,last,total);cursor=end
        output[j]=observe(queries[j],membrane,state,last,total)
    return output,cursor,pulses,skipped

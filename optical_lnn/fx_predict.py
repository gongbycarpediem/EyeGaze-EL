"""Prediction only. No scoring utilities, references, stimulus sequence or score mask."""
import numpy as np
from st_model import fit_positions,drift,decode
from fx_prior import posterior
from fx_motion import decode_events,extend

KEYS=('user','eye','ts','index')
CAL=('cal_user','cal_xy')

def forecast(x,points,info,whole=True):
    assert set(info)==set(KEYS+CAL)
    obs={k:info[k] for k in KEYS}
    track=drift(x,points,*(obs[k] for k in KEYS),.5)
    minimum=decode(track,points)
    prior=points[posterior(track,points,obs,24.).argmin(1)]
    results=dict(previous=minimum,past=prior)
    if whole:
        cal={k:info[k] for k in CAL}
        events,stats=decode_events(track,points,obs,cal,prior,32.,4.,6,True)
        results['event']=events
        results['recording']=extend(track,obs,points,prior,stats,.34,.42,.1)
    return results

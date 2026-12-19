"""Verify all outputs and score each mode with the unmodified frame-level protocol."""
from pathlib import Path
import csv,json,sys,os
import numpy as np
from fx_predict import forecast,fit_positions,KEYS,CAL
from fx_pair import paired
from fx_window import buffer
from cc_metric import HERE,DEST,USERS,locked,digest,loss,ray,score

FX=HERE/'fixation'
D=HERE/'strict'
try:import scipy
except ImportError:
    data=Path(os.environ.get('EBV_RAW','F:/Programs/Eye_gaze/Eye_gaze_v0.9.499/data'))
    sys.path.append(str(data.parents[1]/'Eye_gaze_v0.9.12/deps'))

def angle(x,y):
    scale=1016/(1920**2+1080**2)**.5
    a,b=(np.hypot(400.,np.linalg.norm((v-[960.,540.])*scale,axis=1)) for v in (x,y))
    side=scale*np.linalg.norm(x-y,axis=1)
    return np.degrees(2*np.arcsin(np.sqrt((side**2-(a-b)**2)/(4*a*b))))

def cfg(name):
    return json.loads((FX/f'{name}.json').read_text())

def check(raw=False,write=False,final=False,new_only=False):
    final=final or new_only
    path=FX/'new' if new_only else FX/'final' if final else FX
    for setup in (('precommit','repeat','pair_lock','delay_lock') if final else ('precommit','repeat')):
        config=cfg(setup)
        assert config['protocol']==digest(DEST/'protocol.json')
        for k,h in config['sources'].items():assert digest(HERE/k)==h,k
    replay=json.loads((path/'replay.json').read_text())
    assert replay['declared']==digest(FX/'precommit.json')
    if final:assert replay['pair_lock']==digest(FX/'pair_lock.json')
    for name,val in replay['sha256'].items():assert digest(path/name)==val
    positions=fit_positions(D/'train_labels.npz')
    ds=dict(np.load(D/'train_labels.npz'))
    for user in [1,*range(4,21)]:
        for e in (0,1):
            xy=ds['pos'][(ds['user']==user)&(ds['eye']==e)&ds['static']]
            blocks=1+np.any(xy[1:]!=xy[:-1],axis=1).sum()
            assert len(np.unique(xy,axis=0))==blocks==len(positions)==120
    data=dict(np.load(path/'directions.npz'))
    info={k:data.pop(k) for k in KEYS+CAL}
    saved=dict(np.load(path/'coords.npz'))
    if final and not new_only:
        previous=np.load(FX/'coords.npz')
        for k in previous.files:np.testing.assert_array_equal(previous[k],saved[k])
    for k,x in data.items():
        for name,y in forecast(x,positions,info).items():
            np.testing.assert_array_equal(y,saved[f'{k}_{name}'])
        if final:
            y=paired(x,positions,info)
            np.testing.assert_array_equal(y,saved[f'{k}_paired'])
            if k in ('AB','D','ABCD','CD'):
                for name,r in buffer(x,positions,info).items():
                    np.testing.assert_array_equal(r,saved[f'{k}_{name}'])
    ij=np.concatenate([ix[:len(ix)//2] for u in USERS for e in (0,1)
               for ix in [np.flatnonzero((info['user']==u)&(info['eye']==e))]])
    s={k:x if k in CAL else x[ij] for k,x in info.items()}
    s['ts']=s['ts']+456789123000
    for k in data:
        f=forecast(data[k][ij],positions[::-1],s,False)
        np.testing.assert_array_equal(f['past'],saved[k+'_past'][ij])
    # No reference file opened until forecasts, reordering and prefix checks end.
    ref=locked()
    if raw:
        from st_check import independent
        independent(info,saved['CD_previous' if new_only else 'AB_previous'],raw=True)
    ix=ref['ix']
    y=ref['xy']
    u=ref['user'][ix]
    audit={}
    fields=['user','eye','index','screen_x','screen_y']
    cols=[u,ref['eye'][ix],ref['index'][ix],*y.T]
    for key,pred in saved.items():
        x=pred[ix]
        same=(x==y).all(1)
        e=angle(x,y)
        direct=loss(ray(x),ray(y))
        delta=float(np.max(np.abs(e-direct)))
        assert delta<1e-10
        s=score(ray(pred),info)
        assert abs(s['macro']-np.mean([e[u==j].mean() for j in USERS]))<1e-12
        audit[key]=dict(macro=s['macro'],exact=int(same.sum()),wrong=int((~same).sum()),
                  wrong_by_user=[int(np.count_nonzero(~same[u==j])) for j in USERS],
                  per_user=[r['mean'] for r in s['users'].values()],
                  miss_mean=float(e[~same].mean()) if not same.all() else None,
                  peak=float(e.max()),formula_delta=delta)
        fields.extend([key+'_x',key+'_y',key+'_deg'])
        cols.extend([*x.T,e])
        print(key,round(s['macro'],7),audit[key]['wrong'],audit[key]['wrong_by_user'],flush=True)
    if not new_only:assert audit['AB_previous']['wrong']==98 and abs(audit['AB_previous']['macro']-.04858891222)<1e-10
    result=dict(modes=audit,protocol=digest(DEST/'protocol.json'),train_static_positions=120,
           cal=len(info['cal_user']),prefix_checks_per_group=len(ij),n=len(ix))
    if write:
        assert raw
        (path/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        name=FX/'new'/'frames.csv' if new_only else HERE/'LNN_fixation_frames.csv'
        with name.open('w',encoding='utf-8-sig',newline='') as f:
            table=csv.writer(f)
            table.writerow(fields)
            table.writerows(zip(*cols))
    else:
        expected=json.loads((path/'results.json').read_text())['modes']
        for k in expected:
            assert expected[k]['wrong_by_user']==audit[k]['wrong_by_user']
            np.testing.assert_allclose(expected[k]['per_user'],audit[k]['per_user'],atol=1e-10,rtol=0)

if __name__=='__main__':check('--raw' in sys.argv,'--write' in sys.argv,'--final' in sys.argv,'--new' in sys.argv)

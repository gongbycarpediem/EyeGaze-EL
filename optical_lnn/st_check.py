"""Predict first. Score the immutable coordinates second. NumPy only."""
from st_model import fit_positions,decode,drift
from cc_metric import DEST,HERE,USERS,score,locked,loss,ray,digest
from pathlib import Path
import numpy as np
import os,csv,json,sys

D=HERE/'strict'
KEYS=('user','eye','ts','index')

def predict(inp,points,keys):
    assert set(keys)==set(KEYS)
    z=drift(inp,points,*(keys[k] for k in KEYS),reg=.5)
    return z,decode(z,points)

def independent(keys,px,raw=True,write=False):
    path=Path(os.environ.get('EBV_RAW','F:/Programs/Eye_gaze/Eye_gaze_v0.9.499/data'))/'full_training'
    reference=locked()
    if raw:
        tr=dict(np.load(D/'train_labels.npz'))
        for u in (1,*range(4,21)):
            for e in (0,1):
                with np.load(path/f'user{u}_eye{e}.npz') as f:
                    k=(tr['user']==u)&(tr['eye']==e)&tr['static']
                    take=(f['subject_role']=='train')&f['stable_nominal_window']&f.get('source_readable',True)
                    np.testing.assert_array_equal(tr['index'][k],f['index'][take])
                    np.testing.assert_array_equal(tr['pos'][k],f['screen_col_row'][take])
        coord=[]
        lookup={(u,e,n):i for i,(u,e,n) in enumerate(zip(keys['user'],keys['eye'],keys['index']))}
        assert len(lookup)==41969
        for u in USERS:
            for e in (0,1):
                with np.load(path/f'user{u}_eye{e}.npz') as f:
                    ok=(f['subject_role']=='validation')&f['stable_nominal_window']&f.get('source_readable',True)
                    assert not f['calibration_fit_window'][ok].any()
                    for n,pos in zip(f['index'][ok],f['screen_col_row'][ok]):
                        coord.append([lookup[(u,e,n)],*pos])
        q=np.array(coord)
        ix=q[:,0]
        y=q[:,1:]
        np.testing.assert_array_equal(ix,reference['ix'])
        np.testing.assert_array_equal(y,reference['xy'])
    else:
        ix=reference['ix']
        y=reference['xy']
    x=px[ix]
    wrong=(x!=y).any(1)
    u=keys['user'][ix]
    scale=1016/(1920**2+1080**2)**.5
    a,b=(np.hypot(400.,np.linalg.norm((v-[960.,540.])*scale,axis=1)) for v in (x,y))
    L=scale*np.linalg.norm(x-y,axis=1)
    deg=np.degrees(2*np.arcsin(np.sqrt((L**2-(a-b)**2)/(4*a*b))))
    diff=float(np.max(abs(deg-loss(ray(x),ray(y)))))
    assert diff<1e-10 and len(x)==8011
    if write:
        with (HERE/'LNN_prompt_frames.csv').open('w',newline='',encoding='utf-8-sig') as fo:
            writer=csv.writer(fo)
            writer.writerow(['user','eye','frame_index','original_col','original_row','pred_col','pred_row','error_deg'])
            writer.writerows(zip(u,keys['eye'][ix],keys['index'][ix],*y.T,*x.T,deg))
    return dict(n=len(ix),exact=int((~wrong).sum()),wrong=int(wrong.sum()),wrong_mean_deg=float(deg[wrong].mean()),
       max_deg=float(deg.max()),wrong_counts=[int(wrong[u==i].sum()) for i in USERS],
       max_angle_diff=diff,macro=float(np.mean([deg[u==i].mean() for i in USERS])))

def main(write,raw):
    if write:
        from cc_settle import noise,settle,unit
        p=np.load(DEST/'predictions.npz')
        X={k:p['base_'+k] for k in ('A','B','AB')}
        m=dict(np.load(DEST/'cal_keys.npz'),**np.load(DEST/'shift_keys.npz'))
        extra=[D/f'velocity_{s}'/'rays.npz' for s in (9101,9102,9103)]
        orig=[DEST/f'{a}_{i}'/'rays.npz' for a in ('speed','stretch') for i in (7201,7202,7203,7301,7302,7303)]
        for name,paths in [('new',extra),('all',orig+extra)]:
            v,c=[unit(np.mean([np.load(path)[key] for path in paths],axis=0)) for key in ('v','c')]
            X[name]=noise(settle(v,m,.35,1.5),c,m)
        np.savez_compressed(D/'inputs.npz',**X,**{k:m[k] for k in KEYS})
        with np.load(DEST/'train_preds7201.npz') as f:
            np.savez_compressed(D/'train_labels.npz',**{k:f[k] for k in ('user','eye','index','pos','static')})
    records=dict(np.load(D/'inputs.npz'))
    keys={k:records.pop(k) for k in KEYS}
    points=fit_positions(D/'train_labels.npz')
    # Forecast all frames without any references, stability masks or reference indices.
    outputs={k:predict(v,points,keys) for k,v in records.items()}
    px=outputs['AB'][1]
    if write:np.savez_compressed(D/'coordinates.npz',**{k:v[1] for k,v in outputs.items()})
    saved=np.load(D/'coordinates.npz')
    for k in outputs:np.testing.assert_array_equal(saved[k],outputs[k][1])
    first=np.concatenate([ix[:len(ix)//2] for u in USERS for j in (0,1)
                    for ix in [np.flatnonzero((keys['user']==u)&(keys['eye']==j))]])
    short={k:x[first] for k,x in keys.items()}
    short['ts']=short['ts']+331337000000
    _,sample=predict(records['AB'][first],points[::-1],short)
    np.testing.assert_array_equal(sample,px[first])
    measurements={k:dict(raw=score(records[k],keys),after_drift=score(v,keys),final=score(ray(coord),keys))
                 for k,(v,coord) in outputs.items()}
    result=dict(locked_protocol=digest(DEST/'protocol.json'),decoder=digest(HERE/'st_model.py'),
         train_candidates=len(points),prefix_identical=len(first),independent=independent(keys,px,raw,write),
         totals=measurements)
    print(result['independent'],result['prefix_identical'])
    for k,v in measurements.items():print(k,[round(q['macro'],7) for q in v.values()])
    path=D/'score.json'
    if write:
        assert raw
        path.write_text(json.dumps(result,indent=2))
    else:
        expected=json.loads(path.read_text())
        assert expected['decoder']==result['decoder'] and expected['locked_protocol']==result['locked_protocol']
        np.testing.assert_allclose(result['independent']['macro'],expected['independent']['macro'],atol=1e-11,rtol=0)

if __name__=='__main__':main('--write' in sys.argv,'--raw' in sys.argv)

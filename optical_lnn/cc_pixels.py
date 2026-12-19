"""Independent original-coordinate recheck, no imports from model or scoring code."""
from pathlib import Path
import os,json,csv
import numpy as np

def main(write=False):
    out=Path(__file__).resolve().parent/'continuous'
    root=Path(os.environ.get('EBV_RAW','F:/Programs/Eye_gaze/Eye_gaze_v0.9.499/data'))
    keys=np.load(out/'cal_keys.npz')
    known=list(zip(keys['user'],keys['eye'],keys['index']))
    lut={x:j for j,x in enumerate(known)}
    assert len(known)==len(lut)==41969
    rows=[]; predindex=[]
    for u in (2,21,22,23):
        for side in (0,1):
            with np.load(root/'full_training'/f'user{u}_eye{side}.npz') as d:
                mask=(d['subject_role']=='validation')&d['stable_nominal_window']&d.get('source_readable',True)
                assert not d['calibration_fit_window'][mask].any()
                for i,t,xy in zip(d['index'][mask],d['timestamp_us'][mask],d['screen_col_row'][mask]):
                    predindex.append(lut[(u,side,i)])
                    rows.append([int(u),int(side),int(i),int(t),int(xy[0]),int(xy[1])])
    assert len(set(predindex))==len(rows)==8011
    u=np.array(rows)[:,0]
    ref=np.array(rows)[:,4:6].astype(float)
    counts=[int((u==v).sum()) for v in (2,21,22,23)]
    assert counts==[247,2589,2588,2587]
    scale=(40*25.4)/(1920**2+1080**2)**.5
    center=np.array([960.,540.])
    z=400.
    header=['user','eye','frame','raw_timestamp_us','original_prompt_x','original_prompt_y']
    paths={'original':('original.npz','prediction'),
           'LNN':('extra.npz','full_both_med'),'direction_map':('predictions.npz','final_AB')}
    result={}
    for name,(file,key) in paths.items():
        r=np.load(out/file)[key][predindex]
        assert np.isfinite(r).all() and (r[:,2]>0).all()
        px=center+z*r[:,:2]/r[:,2:]/scale  # neither rounding nor screen-edge clipping
        # Three side lengths of the triangle formed by the eye and two screen points.
        a=np.hypot(z,np.linalg.norm(scale*(ref-center),axis=1))
        b=np.hypot(z,np.linalg.norm(scale*(px-center),axis=1))
        L=scale*np.linalg.norm(px-ref,axis=1)
        s=(L*L-(a-b)**2)/(4*a*b)
        assert np.all((s>=0)&(s<=1))
        angle=np.rad2deg(2*np.arcsin(np.sqrt(s)))
        per=[float(np.mean(angle[u==j])) for j in (2,21,22,23)]
        result[name]=dict(n=len(r),per=per,macro=float(np.mean(per)))
        header.extend([name+'_x',name+'_y',name+'_deg'])
        for row,q,e in zip(rows,px,angle):row.extend([*q.tolist(),float(e)])
    # The released scores and reference are opened ONLY after independent computation.
    stats=json.loads((out/'metrics.json').read_text())['metrics']
    final=json.loads((out/'extra.json').read_text())['full_both_med']['all']
    target=np.load(out/'truth.npz')
    np.testing.assert_array_equal(ref,target['xy'])
    np.testing.assert_array_equal(predindex,target['ix'])
    y=np.c_[scale*(ref-center),np.full(len(ref),z)]
    for j,(name,expected) in enumerate([('original',stats['original']),('LNN',final),('direction_map',stats['final_AB'])]):
        np.testing.assert_allclose(result[name]['per'],[s['mean'] for s in expected['users'].values()],atol=1e-11,rtol=0)
        p=np.load(out/paths[name][0])[paths[name][1]][predindex]
        direct=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(p,y),axis=1),np.sum(p*y,axis=1)))
        err=np.array([row[8+3*j] for row in rows])
        delta=float(np.abs(err-direct).max())
        assert delta<1e-10
        result[name]['max_per_frame_delta']=delta
    print(result,flush=True)
    print('First chronological row:',rows[0])
    if write:
        (out/'pixels.json').write_text(json.dumps(result,indent=2))
        with (out.parent/'LNN_screen_frames.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)

if __name__=='__main__':
    import sys
    main('--write' in sys.argv)

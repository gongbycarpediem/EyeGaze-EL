"""Original-image replay under a NumPy file whitelist. No scored coordinates."""
from fx_fast import *
from st_train import adjust,D
from fx_repeat import C
from fx_finalrun import R
from fx_pair import paired
from fx_window import buffer
from fx_predict import KEYS,CAL,fit_positions,forecast
from cc_refine import inputs
from zero_data import DATA
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

TAGS=dict(AB=(*A,*B),C=C,ABC=(*A,*B,*C))
ALL_TAGS=dict(**TAGS,D=R,ABCD=(*A,*B,*C,*R))

def mask(root):
    allow={}
    for u in VAL:
        for j in (0,1):
            name=f'user{u}_eye{j}'
            src=DATA/'full_training'/(name+'.npz')
            masked=root/src.name
            with np.load(src) as source:
                names=['index','timestamp_us','subject_role','calibration_fit_window','source_readable']
                a={k:source[k] for k in names if k in source.files}
                cal=a['calibration_fit_window']&(a['subject_role']=='cal')
                y=np.full((len(cal),2),-987654321,dtype='i8')
                y[cal]=source['screen_col_row'][cal]
                a['screen_col_row']=y
            np.savez(masked,**a)
            allow[src.resolve()]=masked
            image=DATA/'full_images'/(name+'.npy')
            allow[image.resolve()]=image
    train=(D/'train_labels.npz').resolve()
    allow[train]=train
    return allow

def project(store,final=False,new_only=False):
    from cc_optical import calc
    from cc_ellipse import geom
    from cc_wide import context
    a=val_data(fresh=True)
    assert not a['xy'][~a['cal']].any() and a['cal'].sum()==829
    optic=calc(a)
    data=(a,geom(a,optic),context(a))
    records={}
    for arm,cls in (('speed',AnchorSpeed),('stretch',Adaptive)):
        q=getpool(data,arm)
        seeds=(*C,*R) if new_only else (ALL_TAGS['ABCD'] if final else TAGS['ABC'])
        for i in seeds:
            d=(D if i in C or i in R else DEST)/f'{arm}_{i}'
            run=json.loads((d/'run.json').read_text())
            assert run['train']==TRAIN and run['n']==(133337 if arm=='speed' else 51001)
            torch.manual_seed(i)
            net=cls(arm,q.geom.shape[1]).cuda()
            assert z.fingerprint(net)==run['initial']
            load(net,d)
            assert z.fingerprint(net)==run['final'] and run['final']!=run['initial']
            records[(arm,i)]=predict(net,q)
        print('blind replay',arm,flush=True)
    m=dict(meta(q),**inputs(a,optic))
    info={k:m[k] for k in KEYS+CAL}
    points=fit_positions(D/'train_labels.npz')
    result={}
    compressed={}
    tags=dict(CD=(*C,*R)) if new_only else (ALL_TAGS if final else TAGS)
    for name,seeds in tags.items():
        group=[records[(arm,i)] for arm in ('speed','stretch') for i in seeds]
        v,c=[unit(np.mean([rec[k] for rec in group],axis=0)) for k in ('v','c')]
        x=adjust(v,c,m)
        compressed[name]=x
        result.update({name+'_'+k:o for k,o in forecast(x,points,info).items()})
        if final:result[name+'_paired']=paired(x,points,info)
        if final and name in ('AB','D','ABCD','CD'):
            result.update({name+'_'+k:y for k,y in buffer(x,points,info).items()})
    assert all(a.shape==(41969,2) for a in result.values())
    np.savez_compressed(store/'directions.npz',**compressed,**info)
    np.savez_compressed(store/'coords.npz',**result)

def run(write=False,final=False,new_only=False):
    final=final or new_only
    torch.set_num_threads(2)
    with TemporaryDirectory() as temp:
        temp=Path(temp)
        allowed=mask(temp)
        real=np.load
        used=set()
        def safe(file,*args,**kwargs):
            key=Path(file).resolve()
            assert key in allowed, f'blocked array read: {key.name}'
            used.add(key.name)
            return real(allowed[key],*args,**kwargs)
        np.load=safe
        try:project(temp,final,new_only)
        finally:np.load=real
        assert len(used)==17
        paths=['directions.npz','coords.npz']
        target=FX/'new' if new_only else FX/'final' if final else FX
        if write and final:target.mkdir(exist_ok=True)
        if write:
            for k in paths:
                with (target/k).open('xb') as f:f.write((temp/k).read_bytes())
            save(target/'replay.json',dict(allowed_sources=sorted(used),noncal_dummy=-987654321,
                checked_initial_and_final=12 if new_only else (24 if final else 18),declared=digest(FX/'precommit.json'),
                pair_lock=digest(FX/'pair_lock.json') if final else None,
                sha256={name:digest(target/name) for name in paths},direction_timestamps=41969))
        else:
            for k in paths:
                with np.load(temp/k) as a,np.load(target/k) as b:
                    assert set(a.files)==set(b.files)
                    for f in a.files:
                        if a[f].dtype.kind=='f':np.testing.assert_allclose(a[f],b[f],rtol=0,atol=1e-6)
                        else:np.testing.assert_array_equal(a[f],b[f])
        print('Raw-eye replay complete. All coordinate forecasts generated before scoring.')

if __name__=='__main__':run('--write' in sys.argv,'--final' in sys.argv,'--new' in sys.argv)

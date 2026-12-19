"""Reference authority: the row, column and timestamp in the original image basename."""
import json,os,hashlib
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE/'screen_full'
RAW=Path(os.environ.get('EBV_RAW','F:/Programs/Eye_gaze/Eye_gaze_v0.9.499/data'))
TRAIN=[1,*range(4,21)]
VALID=[2,21,22,23]

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def stream(u,side):
    key=f'user{u}_eye{side}'
    meta=json.loads((RAW/'full_training'/f'{key}.json').read_text())
    folder=Path(meta['raw_event_file']).parent
    if 'EBV_NATIVE' in os.environ:folder=Path(os.environ['EBV_NATIVE'])/f'user{u}'/str(side)
    return RAW/'full_training'/f'{key}.npz',folder,meta

def filename_index(folder):
    records={}
    for name in os.listdir(folder/'frames'):
        if not name.endswith('.png'):continue
        idx,row,col,s,t=name[:-4].split('_')
        idx=int(idx)
        if idx in records:raise ValueError('duplicate native frame')
        records[idx]=(int(col),int(row),s,int(t))
    return records

def labels(role):
    users={'train':TRAIN,'validation':VALID}[role]
    tables=[]
    for u in users:
        for side in (0,1):
            path,folder,_=stream(u,side)
            names=filename_index(folder)
            with np.load(path,allow_pickle=False) as d:
                K=(d['subject_role']==role)&d.get('source_readable',True)
                index=d['index'][K]
                x,y,s,t=map(np.asarray,zip(*[names[i] for i in index]))
                raw=np.c_[x,y]
                np.testing.assert_array_equal(t,d['timestamp_us'][K])
                np.testing.assert_array_equal(s,d['stimulus'][K])
                np.testing.assert_array_equal(raw,d['screen_col_row'][K])
                target=np.isin(s,['s','p'])
                assert (raw[target]>0).all() and (raw[~target]==0).all()
                cal=d['calibration_fit_window'][K]
                if role=='validation':assert not cal.any()
                tables.append(dict(user=np.full(len(x),u),eye=np.full(len(x),side),index=index,ts=t,xy=raw,
                    label=target,stable=d['stable_nominal_window'][K],cal=cal,pursuit=s=='p'))
    data={k:np.concatenate([r[k] for r in tables]) for k in tables[0]}
    size=(len(data['user']),int(data['label'].sum()),int(data['stable'].sum()))
    if size!=((261663,244972,51001) if role=='train' else (41969,40023,8011)):
        raise ValueError('Population mismatch: '+str(size))
    return data

def token(a):
    arr=np.column_stack([a[k] for k in ('user','eye','index','ts','xy','label','stable','cal','pursuit')])
    return hashlib.sha256(arr.astype('<i8').tobytes()).hexdigest()

def counts(a):
    return {str(u):dict(n=int((a['user']==u).sum()),**{
        k:int(a[k][a['user']==u].sum()) for k in ('label','stable','cal','pursuit')})
        for u in np.unique(a['user'])}

if __name__=='__main__':
    RUN.mkdir(exist_ok=True)
    record={}
    for role in ('train','validation'):
        a=labels(role)
        record[role]=dict(sha=token(a),counts=counts(a))
        print(role,record[role],flush=True)
        if role=='validation':
            with np.load(HERE/'continuous/truth.npz') as old:
                for k in ('user','eye','index'):np.testing.assert_array_equal(a[k],old[k])
                np.testing.assert_array_equal(np.flatnonzero(a['stable']),old['ix'])
                np.testing.assert_array_equal(a['xy'][a['stable']],old['xy'])
    with (RUN/'population.json').open('x') as f:json.dump(record,f,indent=2)

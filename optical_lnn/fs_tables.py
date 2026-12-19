"""Produce a coordinate audit and a decomposition of the unchanged full score."""
from fs_score import *
from fs_source import HERE,stream
import csv

def write():
    c=Scorer()
    a=c.r
    mask=a['label']
    u=a['user'][mask]
    filename={}
    age={}
    for uid in VALID:
        for side in (0,1):
            _,folder,_=stream(uid,side)
            files=[]
            for path in (folder/'frames').glob('*.png'):
                n,row,col,stim,ts=path.stem.split('_')
                key=(uid,side,int(n))
                filename[key]=path.name
                files.append((int(ts),key,stim,row,col))
            prev=None
            for t,k,mode,r,x in sorted(files):
                if (mode,r,x)!=prev:start=t
                age[k]=t-start; prev=(mode,r,x)
    st=a['stable'][mask];moving=a['pursuit'][mask]
    triples=list(zip(u,a['eye'][mask],a['index'][mask]))
    early=np.array([age[r]<300000 for r in triples])&~st&~moving
    groups=[st,early,~(moving|st|early),moving]
    assert np.all(np.asarray(groups).sum(0)==1)
    columns=[u,a['eye'][mask],a['index'][mask],a['ts'][mask],[filename[r]for r in triples],
             *a['xy'][mask].T,st.astype(int)]
    header=['user','eye','frame','time_us','original_filename','screen_col','screen_row','in_original_8011']
    table=dict(groups=['stable','static_first_300ms','other_static','moving'],sizes=[int(z.sum())for z in groups],scores={})
    names=['Final','LNN','SNN','CalSNN','Fusion','Gated','Temporal','old_end_to_end','old_past','old_recording']
    for key in names:
        summ,xy,err=c.score(RUN/f'{key}.npz')
        header.extend([key+'_col',key+'_row',key+'_deg'])
        columns.extend([*xy.T,err])
        contributions=[float(np.mean([err[g&(u==j)].sum()/np.count_nonzero(u==j)for j in VALID])) for g in groups]
        assert abs(sum(contributions)-summ['full']['macro'])<1e-12
        table['scores'][key]=dict(**summ,contributions=contributions)
        print(key,summ['full']['macro'],summ['stable']['macro'],contributions)
    with (HERE/'screen_18x4_frames.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(header);writer.writerows(zip(*columns))
    (RUN/'parts.json').write_text(json.dumps(table,indent=2))
    print('n',table['sizes'])

if __name__=='__main__':write()

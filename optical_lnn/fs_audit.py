"""Enforce disjoint participants and replay every training batch permutation."""
from fs_source import *
from fs_score import Scorer,KEYS
import tempfile,sys

def require(ok,reason):
    if not ok:raise ValueError(reason)

def check_manifest(m,users):
    require(m['train']==TRAIN and not set(m['train'])&set(VALID),'invalid users')
    require(m['train_counts']==np.bincount(users).tolist(),'wrong training counts')
    require(m['n']==len(users)==244972 and m['frozen']==0,'wrong training coverage')

def check_train(kinds,orders=True):
    if orders:import torch
    a=labels('train')
    population=json.loads((RUN/'population.json').read_text())
    require(token(a)==population['train']['sha'],'changed training labels')
    require(np.unique(a['user']).tolist()==TRAIN,'training set missing users')
    who=a['user'][a['label']]
    expected={str(k):int(np.count_nonzero(who==k)) for k in TRAIN}
    tests={}
    for kind in kinds:
        for seed in (9501,9502):
            d=RUN/(kind+'_'+str(seed))
            m=json.loads((d/'done.json').read_text())
            for k,z in json.loads((d/'start.json').read_text()).items():require(m[k]==z,'changed start metadata')
            check_manifest(m,who)
            for k,f in [('trainer',HERE/'fs_fit.py'),('weights',d/'net.pt'),
                        ('epochs_sha',d/'epochs.jsonl'),('population',RUN/'population.json')]:
                require(sha(f)==m[k],k)
            if kind!='LNN':require(sha(HERE/'fs_spike.py')==m['spiking'],'event model')
            require(m['initial']!=m['final'] and m['seed']==seed and m['kind']==kind,'wrong model')
            lines=(d/'epochs.jsonl').read_text().splitlines()
            require(len(lines)==m['epochs']==32,'incomplete training')
            if orders:gen=torch.Generator().manual_seed(seed)
            for j,ln in enumerate(lines,1):
                r=json.loads(ln)
                require(r['users']==expected and r['epoch']==j and r['steps']==479 and r['distinct_frames']==len(who),'epoch mismatch')
                if orders:
                    perm=torch.randperm(len(who),generator=gen).numpy()
                    require(hashlib.sha256(perm.tobytes()).hexdigest()==r['order'],'incorrect permutation')
                    require(np.all(np.bincount(perm)==1),'missing or repeated training index')
            tests[d.name]=len(lines)
    return tests

def rejections(s):
    p=dict(np.load(RUN/'LNN.npz'))
    tests=[]
    with tempfile.TemporaryDirectory() as name:
        h=Path(name)/'bad.npz'
        for issue in ['reference_override','dropped_frame','wrong_user','shifted_time','reordered','nonfinite']:
            q=dict(p)
            if issue=='reference_override':q['reference']=q['pred_xy']
            if issue=='dropped_frame':q={k:x[:-1] for k,x in q.items()}
            if issue=='wrong_user':q['user']=np.where(q['user']==2,1,q['user'])
            if issue=='shifted_time':q['ts']=q['ts']+40000
            if issue=='reordered':q={k:x[::-1] for k,x in q.items()}
            if issue=='nonfinite':q['pred_xy']=q['pred_xy'].copy();q['pred_xy'][0,0]=np.nan
            np.savez(h,**q)
            try:s.score(h)
            except ValueError:tests.append(issue)
            else:raise AssertionError('accepted '+issue)
    trial=json.loads((RUN/'LNN_9501/done.json').read_text())
    trial['train'][0]=VALID[0]
    try:check_manifest(trial,None)
    except ValueError:tests.append('train_val_overlap')
    else:raise AssertionError('train/val overlap accepted')
    return tests

def audit():
    s=Scorer()
    tests=check_train(['LNN','SNN','Fusion','Gated','Temporal'])
    tr=json.loads((RUN/'temporal_source.json').read_text())
    require(tr['code']==sha(HERE/'fs_temporal.py') and tr['material']==sha(HERE/'fs_material.py'),'temporal sources')
    if (RUN/'inputs/train.npz').is_file():
        require(tr['train_input']==sha(RUN/'inputs/train.npz'),'stage-two input mismatch')
    gs=json.loads((RUN/'gated_source.json').read_text())
    require(gs['code']==sha(HERE/'fs_gate.py'),'motion model mismatch')
    events=json.loads((RUN/'event_sources.json').read_text())
    require({(r['user'],r['eye'])for r in events}=={(u,e)for u in TRAIN+VALID for e in (0,1)},'event stream coverage')
    require(len(set(x['native_sha']for x in events))==len(events)==44,'duplicated raw event streams')
    feature=json.loads((RUN/'training_features.json').read_text())
    require(all(v['max_diff']<=1e-4 for v in feature.values()),'training measurements')
    report=dict(epochs_checked=tests,rejected=rejections(s),scorer=sha(HERE/'fs_score.py'),
                streams=len(events),event_total=sum(x['parsed']for x in events),
                training_feature_check=feature)
    report['results']={path.stem:s.score(path)[0]for path in sorted(RUN.glob('*.npz'))}
    print('checked epochs',tests,flush=True)
    for k,x in report['results'].items():print(k,x['full']['macro'],x['stable']['macro'])
    if '--write' in sys.argv:
        (RUN/'verified.json').write_text(json.dumps(report,indent=2))
    else:
        stored=json.loads((RUN/'verified.json').read_text())
        require(stored['scorer']==report['scorer'] and stored['epochs_checked']==tests,'inconsistent audit')
        for k,rec in stored['results'].items():
            for split in rec:np.testing.assert_allclose(report['results'][k][split]['users'],rec[split]['users'],atol=1e-10,rtol=0)

if __name__=='__main__':audit()

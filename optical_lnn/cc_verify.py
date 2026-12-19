"""CPU re-scoring and independent NumPy implementation of the neural readout."""
from cc_metric import *

def config(name):
    return json.loads((DEST/f'{name}.json').read_text(encoding='utf-8'))

def mapped(points,weights,seeds):
    def one(p,s):
        w=lambda k:weights[str(s)+'_'+k].astype('f8')
        xy=p@w('freq')
        r=np.concatenate([np.cos(xy),np.sin(xy)],1)
        for k in ('body.0','body.2','body.4'):
            r=r@w(k+'.weight').T+w(k+'.bias')
            r=np.tanh(r) if k=='body.4' else r/(1.+np.exp(-r))
        return unit(p+.08*r)
    chunks=np.array_split(points,max(1,(len(points)+2047)//2048))
    return np.concatenate([unit(sum(one(q,s) for s in seeds)) for q in chunks])

def probe(p,weights):
    # A derivative check, not an estimate of gaze error. No target inputs.
    h=.25
    theta=np.deg2rad(h)
    u=unit(np.cross(p,[0.,1.,0.]))
    v=unit(np.cross(p,u))
    response=[]
    for d in (u,v):
        a,b=[mapped(p*np.cos(theta)+sign*d*np.sin(theta),weights,[8101,8201])
             for sign in (-1,1)]
        response.append(loss(a,b)/(2*h))
    return [float(np.median(x)) for x in response]

def inspect(data,truth):
    scoreset=set(map(tuple,truth['xy']))
    c=config('coverage')
    tr=set(map(tuple,c['train_xy']))
    result=dict(training_positions=len(tr),scoring_positions=len(scoreset),
          shared_positions=len(tr&scoreset),unique_final_rays=len(np.unique(data['final_AB'][truth['ix']],axis=0)))
    # Diagnostics never select which model predicts a frame. Score every model
    # on the unchanged population first, then separately count the withdrawn cases.
    for name,where,compare in [('mapper',c['omitted_from_map'],['base_A','final_A','omit_A']),
                               ('end_to_end',config('hold')['withheld'],['spectral_A','spectral_hold'])]:
        withdrawn=set(map(tuple,where))
        mask=np.array([tuple(q) in withdrawn for q in truth['xy']])
        ix=truth['ix']
        row=dict(removed=len(where),observed_removed=len(withdrawn&scoreset),n=int(mask.sum()))
        for k in compare:
            err=loss(data[k][ix],ray(truth['xy']))
            def summary(sub):
                user=truth['user'][ix]
                sel=[err[sub&(user==i)] for i in USERS]
                assert all(len(r)>0 for r in sel)
                return dict(macro=float(np.mean([r.mean() for r in sel])),n=[len(r) for r in sel])
            row[k]=dict(removed=summary(mask),retained=summary(~mask))
        result[name]=row
    return result

def verify(write=False):
    m=dict(np.load(DEST/'cal_keys.npz'))
    truth=locked()
    data=dict(np.load(DEST/'predictions.npz'))
    data['original']=np.load(DEST/'original.npz')['prediction']
    scores={k:score(p,m) for k,p in data.items()}
    audit=inspect(data,truth)
    weights=dict(np.load(DEST/'mapper.npz'))
    recheck={}
    for k,seeds in [('A',[8101]),('B',[8201]),('AB',[8101,8201])]:
        y=mapped(data['base_'+k],weights,seeds)
        err=float(loss(y,data['final_'+k]).max())
        assert err<.001
        recheck[k]=dict(max_direction_difference=err,macro=score(y,m)['macro'])
    audit.update(readout_cpu=recheck,median_response_gain=probe(data['base_AB'][truth['ix']],weights))
    results=dict(protocol=digest(DEST/'protocol.json'),metrics=scores,diagnostics=audit)
    for k,e in scores.items():
        print(k,round(e['macro'],6),[round(x['mean'],4) for x in e['users'].values()])
    if write:
        with (DEST/'metrics.json').open('x') as f:json.dump(results,f,indent=2)
    else:
        def check(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:check(a[k],b[k])
            elif isinstance(a,str):assert a==b
            else:np.testing.assert_allclose(a,b,atol=1.e-8,rtol=0)
        check(results,config('metrics'))
    print('Audit',audit)

if __name__=='__main__':
    import sys
    verify('--write' in sys.argv)

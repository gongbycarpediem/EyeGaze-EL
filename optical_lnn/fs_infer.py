"""Inference from eye pixels and events with all query labels absent."""
from fs_fit import network,SPool,relative,build_anchors,pool,z
from fs_source import RUN,VALID,TRAIN,HERE,RAW,stream,sha,np
from fs_legacy import project
from fs_spike import snn_pool,event_tensor
from fs_gate import Motion
from cc_train import val_data,cuda,torch,unit
from cc_optical import calc
from cc_ellipse import geom
from cc_wide import context
from pathlib import Path
from tempfile import TemporaryDirectory
import json,sys

def prepare(root):
    mapping={}
    for u in VALID:
        for e in (0,1):
            path,folder,_=stream(u,e)
            with np.load(path) as z0:
                d={k:z0[k] for k in ('subject_role','index','timestamp_us','calibration_fit_window','source_readable') if k in z0}
                s=d['calibration_fit_window'] & (d['subject_role']=='cal')
                col=np.zeros((len(s),2),'i8')
                col[s]=z0['screen_col_row'][s]
            np.savez(root/path.name,screen_col_row=col,**d)
            mapping[path.resolve()]=root/path.name
            q=RAW/'full_images'/f'user{u}_eye{e}.npy'
            mapping[q.resolve()]=q
    return mapping

def inputs():
    a=val_data(fresh=True)
    assert not a['xy'][~a['cal']].any()
    assert sorted(set(a['user']))==VALID and len(np.flatnonzero(a['cal']))==829
    optical=calc(a)
    g=relative(a,geom(a,optical))
    a['patch']=context(a)
    p=build_anchors(pool(a,g,cls=SPool))
    only=snn_pool({k:val for k,val in a.items() if k not in ('base','patch','shift','aux')})
    only.ev=event_tensor(a,raw=True)
    return p,only

def calibrate_events(r,c,p):
    a=p.a
    xy=project(r);obs=project(c)
    for user in VALID:
        q=a['user'][p.val]==user
        use=a['user'][p.cal]==user
        y=a['xy'][p.cal]
        points=np.unique(y[use],axis=0)
        measures=[obs[use&(y==v).all(1)] for v in points]
        src=np.stack([np.median(x,0) for x in measures])
        design=lambda x:np.c_[np.ones(len(x)),(x-[960.,540.])/[810.,390.]]
        delta=points-src
        X=design(src)
        spread=np.array([np.median(np.linalg.norm(v-s,axis=1)) for v,s in zip(measures,src)])
        w=1/(1.+(np.linalg.norm(delta,axis=1)/400.)**4+(spread/120.)**2)
        W=X.T*w
        coeff=np.linalg.solve(W@X+np.eye(3),W@delta)
        xy[q]+=design(xy[q])@coeff
    return xy

def solution(root,kinds):
    p,q=inputs()
    ids={k:p.a[k][p.val]for k in ('user','eye','index','ts')}
    for name in kinds:
        mode=dict(ZeroEvents='Fusion',ZeroGated='Gated',CalSNN='SNN').get(name,name)
        data=q if mode=='SNN' else p
        if hasattr(p,'ev'):del p.ev
        if mode in ('Fusion','Gated'):p.ev=q.ev if name==mode else torch.zeros_like(q.ev)
        result=[];supports=[]
        for seed in (9501,9502):
            d=RUN/f'{mode}_{seed}'
            torch.manual_seed(seed)
            net=(Motion(mode,p.geom.shape[1]) if mode=='Gated' else network(mode,data)).cuda()
            log=json.loads((d/'done.json').read_text())
            assert log['train']==TRAIN and log['initial']==z.fingerprint(net)
            assert sha(d/'net.pt')==log['weights']
            net.load_state_dict(torch.load(d/'net.pt',weights_only=True))
            assert z.fingerprint(net)==log['final'] and log['initial']!=log['final']
            v=unit(z.predict(net,data,data.val)+z.predict(net,data,data.val,mirror=1))
            result.append(v)
            if name=='CalSNN':
                supports.append(unit(z.predict(net,q,q.cal)+z.predict(net,q,q.cal,mirror=1)))
            else:
                np.savez_compressed(root/f'{name}_{seed}.npz',pred_xy=project(v),**ids)
        combined=unit(np.mean(result,axis=0))
        coords=calibrate_events(combined,unit(np.mean(supports,axis=0)),q) if name=='CalSNN' else project(combined)
        np.savez_compressed(root/f'{name}.npz',pred_xy=coords,**ids)
        print('forecast',name,len(p.val),flush=True)

def main(kinds,write=False):
    torch.set_num_threads(2)
    with TemporaryDirectory() as td:
        root=Path(td)
        store=root/'products';store.mkdir()
        table=prepare(root)
        real=np.load
        def safe(name,*args,**kwargs):
            return real(table[Path(name).resolve()],*args,**kwargs)
        np.load=safe
        try:solution(store,kinds)
        finally:np.load=real
        for src in store.glob('*.npz'):
            dst=RUN/src.name
            if write:
                with dst.open('xb') as f:f.write(src.read_bytes())
            else:
                with np.load(dst) as l,np.load(src) as r:
                    for k in r.files:np.testing.assert_allclose(l[k],r[k],atol=1e-5,rtol=0)
        print('labels masked. complete.',flush=True)

if __name__=='__main__':
    kinds=[k for k in sys.argv[1:] if k!='--write']
    main(kinds or ['LNN','SNN','Fusion','ZeroEvents','Gated','ZeroGated','CalSNN'],'--write' in sys.argv)

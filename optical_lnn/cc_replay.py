"""Reconstruct the image measurements and run the selected weights on masked inputs."""
from cc_fuse import *
from cc_stretch import Adaptive
from cc_spectrum import Spectrum
from cc_region import Region
from cc_readout import Mapper
from cc_optical import calc
from cc_ellipse import geom
from cc_refine import inputs
from cc_metric import loss

A=(7201,7202,7203)
B=(7301,7302,7303)

def integrity():
    report={}
    for log in sorted(DEST.glob('*/run.json')):
        d=log.parent
        r=json.loads(log.read_text())
        assert r['train']==TRAIN and np.nonzero(r['n_by_user'])[0].tolist()==TRAIN
        assert sum(r['n_by_user'])==r['n']
        assert r['scoring']==digest(DEST/'protocol.json') and r['frozen']==0
        assert len(r['history'])==r['epochs'] and np.isfinite(r['history']).all()
        assert digest(d/'trained.pt')==r['weight']
        name=r['kind']
        if name not in ['hold','omit','restricted']:
            assert r['n']==(133337 if name in ['speed','move','mixed'] else 51001)
        torch.manual_seed(r['seed'])
        state=torch.load(d/'trained.pt',map_location='cpu',weights_only=True)
        if 'freq' in state and 'parity' not in state:
            assert r['trainer']==digest(HERE/'cc_readout.py')
            net=Mapper(1.05 if name=='slow' else 1.85)
        else:
            assert r['trainer']==digest(HERE/'cc_train.py')
            typ=dict(field=Anchored,support=Anchored,adapt=Anchored,move=Predictive,speed=AnchorSpeed,
                     stretch=Adaptive,spectral=Spectrum,hold=Spectrum,region=Region,restricted=Region).get(name,Binocular)
            n=len(state['parity'])-(3 if name in ('move','speed') else 0)
            net=typ(name,n)
        assert z.fingerprint(net)==r['initial']
        for key,param in net.named_parameters():assert not torch.equal(param,state[key]),(name,key)
        net.load_state_dict(state)
        assert z.fingerprint(net)==r['final']
        report[d.name]=dict(initial=r['initial'],final=r['final'],train_examples=r['n'])
    for path,field in (('repeat_lock.json','source'),('readout_lock.json','sources_hash')):
        conf=json.loads((DEST/path).read_text())
        for f,h in conf[field].items():assert digest(HERE/f)==h,f
    return report

def replay():
    a=val_data(fresh=True)
    assert np.unique(a['user']).tolist()==VAL and not a['xy'][~a['cal']].any()
    assert np.all(a['cal']<=(a['split']==2)) and a['cal'].sum()==829
    optic=calc(a)
    limb=geom(a,optic)
    rel=relative(a,limb)
    wide=context(a)
    inp=inputs(a,optic)
    shift=dict(np.load(DEST/'shift_keys.npz'))
    meta0=dict(np.load(DEST/'cal_keys.npz'))
    for k in shift:np.testing.assert_allclose(shift[k],inp[k],atol=1e-6,rtol=0)
    data={}
    delta={}
    families=[('speed',AnchorSpeed),('stretch',Adaptive),('spectral',Spectrum),('hold',Spectrum)]
    extra=(DEST/'extra.npz').is_file()
    if extra:families.extend([('region',Region),('restricted',Region)])
    for arm,typ in families:
        g=limb if arm in ('stretch','region','restricted') else rel
        q=build_anchors(pool(a,g,cls=AnchorPool))
        if arm!='speed':q.patch=cuda(wide)
        m=meta(q)
        for k in m:np.testing.assert_array_equal(m[k],meta0[k])
        model=typ(arm,g.shape[1]).cuda()
        seeds=(7401,7402,7403) if arm in ('region','restricted') else A if arm=='hold' else (*A,*B)
        for j in seeds:
            key=f'{arm}_{j}'
            d=DEST/key
            model.load_state_dict(torch.load(d/'trained.pt',weights_only=True))
            pred=predict(model,q)
            data[key]=pred
            if (d/'rays.npz').is_file():
                old=dict(np.load(d/'rays.npz'))
                delta[key]=max(float(loss(pred[k],old[k]).max()) for k in old)
                assert delta[key]<1e-4
        print('replayed',arm,flush=True)
    from cc_collect import base,readouts
    blind=base(data)
    blind.update(readouts(blind))
    compact=dict(np.load(DEST/'predictions.npz'))
    if extra:
        from cc_extra import forecasts
        blind.update(forecasts(data))
        compact.update(np.load(DEST/'extra.npz'))
        assert json.loads((DEST/'region_lock.json').read_text())['model']==digest(HERE/'cc_region.py')
    maxdiff={k:float(loss(pred,compact[k]).max()) for k,pred in blind.items()}
    assert max(maxdiff.values())<.001
    state=dict(weight_check=integrity(),predictions=len(meta0['user']),
               separate_cal=len(meta0['cal_user']),val_screen_labels_in_inputs=0,
               per_net_maxdiff_degrees=delta,aggregate_maxdiff_degrees=maxdiff)
    print('replayed',len(data),'networks with max angular difference',max(maxdiff.values()),flush=True)
    return state

if __name__=='__main__':
    torch.set_num_threads(2)
    report=replay()
    path=DEST/('audit_final.json' if (DEST/'extra.npz').exists() else 'audit_replay.json')
    if not path.exists():save(path,report)

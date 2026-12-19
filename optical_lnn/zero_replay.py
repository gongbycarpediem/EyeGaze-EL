"""Regenerate validation predictions with only eye pixels, clock and separate CAL.

No feature/patch caches, automatic center files or evaluation coordinates in
the inference pool. Open the scoring file only after generating predictions.
"""
import json,hashlib
import numpy as np
import torch
from zero_data import HERE,OUT,DATA,TRAIN,VAL,locate,digest,save,check
from zero_cal import describe,calibrate
from zero_residual import adjust
from zero_train import windows,Pool,ScreenNet,predict,fingerprint
from zero_metrics import SEEDS,ARMS,angular


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def raw_stream(u,eye,record,saved):
    check()
    key=f'user{u}_eye{eye}'
    with np.load(DATA/'full_training'/(key+'.npz')) as z:
        role=z['subject_role']
        fit=(role=='cal')&z['calibration_fit_window']
        ids=np.flatnonzero((fit|(role=='validation'))&z.get('source_readable',True))
        cal=fit[ids]
        assert not np.any(z['calibration_fit_window'][ids[~cal]])
        xy_cal=z['screen_col_row'][ids[cal]]
        idx=z['index'][ids]
        ts=z['timestamp_us'][ids]
    pix=hashlib.sha256()
    image=np.load(DATA/'full_images'/(key+'.npy'),mmap_mode='r')
    aux=[]
    patches=[]
    for i in range(0,len(ids),256):
        im=np.ascontiguousarray(image[ids[i:i+256]])
        pix.update(im)
        x,y=locate(torch.as_tensor(im,device='cuda'))
        aux.append(x.cpu().numpy())
        patches.append(y.cpu().numpy())
    assert pix.hexdigest()==record['pixels']
    aux=np.concatenate(aux)
    m=calibrate(aux[cal],xy_cal)
    assert idx[cal].tolist()==saved['cal_indices']
    for k,v in m.items():
        np.testing.assert_allclose(v,saved[k],rtol=1.e-5,atol=1.e-5)
    g=describe(aux,m)
    return dict(index=idx,ts=ts,user=np.full(len(ids),u),eye=np.full(len(ids),eye),
                split=np.where(cal,2,1),patch=np.concatenate(patches),
                base=g,corrected=adjust(g.copy(),m))


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    raw=read(OUT/'raw.json')
    cal=read(OUT/'calibration.json')
    assert raw['code']==digest(HERE/'zero_data.py') and cal['code']==digest(HERE/'zero_cal.py')
    assert raw['train']==TRAIN and raw['val']==VAL and not set(TRAIN)&set(VAL)
    assert len(set(x['pixels'] for x in raw['streams']))==44
    streams={(r['user'],r['eye']):r for r in raw['streams']}
    target_counts=[sum(streams[u,side]['target'] for side in (0,1)) if u in TRAIN else 0
                   for u in range(1+max(TRAIN))]
    chunks=[raw_stream(u,side,streams[u,side],cal['models'][f'{u}_{side}'])
            for u in VAL for side in (0,1)]
    a={k:np.concatenate([x[k] for x in chunks]) for k in chunks[0]}
    cuda=lambda v:torch.as_tensor(v,device='cuda')
    # No evaluation target positions, stimulus identifiers, masks or model
    # checkpoints other than the nine final, freshly trained models.
    pool=Pool.__new__(Pool)
    pool.patch=cuda(a['patch'])
    pool.k,pool.dt,pool.live=map(cuda,windows(a))
    ids=np.flatnonzero(a['split']==1)
    assert len(ids)==41969 and (a['split']==2).sum()==829
    predictions={}
    details={}
    for arm in ARMS:
        pool.geom=cuda(a['corrected'] if arm=='residual' else a['base'])
        for s in SEEDS:
            tag=f'{arm}_{s}'
            d=OUT/tag
            h,p,r=[read(d/f'{k}.json') for k in ('history','protocol','complete')]
            hashes=dict(raw=raw['data'],features=cal['features'],patch=raw['patch'],
                        raw_code=raw['code'],cal_code=cal['code'])
            if arm=='residual':hashes['residual_code']=digest(HERE/'zero_residual.py')
            assert p['hashes']==hashes and p['code']==digest(HERE/'zero_train.py')
            assert p['train']==TRAIN and p['val']==VAL and p['frozen']==0
            assert len(h)==p['epochs']==120 and sum(target_counts)==51001
            for ep,row in enumerate(h,1):
                assert row['epoch']==ep and row['n']==51001 and row['by_user']==target_counts
            torch.manual_seed(s)
            net=ScreenNet(arm)
            assert fingerprint(net)==p['initial_sha256']==r['initial_sha256']
            assert sum(x.numel() for x in net.parameters() if x.requires_grad)==p['parameters']==27197
            assert digest(d/'final.pt')==r['file']
            fit=torch.load(d/'final.pt',map_location='cpu',weights_only=True)
            assert fit['arm']==arm and fit['seed']==s and fit['epoch']==120
            change={k:float((fit['state'][k]-x.detach()).abs().max()) for k,x in net.named_parameters()}
            assert change==r['max_change_by_tensor'] and min(change.values())>0.
            net.load_state_dict(fit['state'])
            assert fingerprint(net)==r['final_sha256']!=r['initial_sha256']
            pred=predict(net.cuda(),pool,ids)
            predictions[tag]=pred
            details[tag]=dict(trainable_tensors=len(change),verified_epochs=len(h),
                  init_verified=True,changed_all_tensors=True,full_prediction_sha256=hashlib.sha256(pred).hexdigest())
            if (d/'val.npy').exists():
                v=np.load(d/'val.npy')
                details[tag]['full_max_abs']=float(np.abs(pred-v).max())
                np.testing.assert_allclose(pred,v,atol=2e-5,rtol=0)
    # Only now retrieve scored keys and compare with archived ray vectors.
    data=dict(np.load(OUT/'rays.npz'))
    keys=['user','eye','index','ts']
    full={t:i for i,t in enumerate(zip(*(a[k][ids] for k in keys)))}
    subset=[full[t] for t in zip(*(data[k] for k in keys))]
    assert len(full)==len(ids) and len(set(subset))==len(subset)==22393
    for tag,pred in predictions.items():
        cache=data['ray_'+tag]
        error=angular(pred[subset],cache)
        details[tag]['max_replay_delta_deg']=float(error.max())
        assert error.max()<.002
        print(tag,details[tag])
    report=dict(train=TRAIN,train_frames_by_user=target_counts,val=VAL,cal_frames=829,
        inferred=len(ids),scored=len(subset),inference_fields=['patch','geometry','time_gaps','live'],
        full_streams_unique=44,cal_refit=True,models=details)
    if not (OUT/'replay.json').exists():save(OUT/'replay.json',report)
    else:
        initial=read(OUT/'replay.json')['models']
        print('Bit-identical full predictions:',all(r['full_prediction_sha256']==initial[k]['full_prediction_sha256']
                                                     for k,r in details.items()))
    print('Replay passed.')


if __name__=='__main__':main()

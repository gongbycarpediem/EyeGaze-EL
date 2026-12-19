"""Blinded replay from 8 raw streams. No validation screen positions in inputs."""
from goal_geometry import *
from goal_motion import templates,motion
from goal_track import track,Predictive
from goal_delay import extend


def stream(u,j):
    name=f'user{u}_eye{j}'
    with np.load(DATA/'full_training'/(name+'.npz')) as src:
        role=src['subject_role']
        sel=np.flatnonzero(np.isin(role,['cal','validation'])&src.get('source_readable',True))
        split=np.where(role[sel]=='cal',2,1)
        cal=src['calibration_fit_window'][sel]
        assert (split[cal]==2).all()
        xy=np.zeros((len(sel),2),int)
        xy[cal]=src['screen_col_row'][sel[cal]]
        idx=src['index'][sel]
        ts=src['timestamp_us'][sel]
    im=np.load(DATA/'full_images'/(name+'.npy'),mmap_mode='r')
    cuda=lambda x:torch.as_tensor(np.ascontiguousarray(x),device='cuda')
    ref=templates(cuda(im[sel[cal]]))
    replies=[]
    for i in range(0,len(sel),256):
        pixels=cuda(im[sel[i:i+256]])
        f,p=locate(pixels)
        replies.append((f.cpu().numpy(),p.cpu().numpy(),motion(pixels,ref)))
    raw,patch,shift=map(np.concatenate,zip(*replies))
    m=calibrate(raw[cal],xy[cal])
    base=adjust(describe(raw,m),m)
    return dict(eye=np.full(len(idx),j),user=np.full(len(idx),u),split=split,cal=cal,
                index=idx,ts=ts,xy=xy,patch=patch,aux=raw,shift=shift,base=base)


def views(a):
    base=a['base']
    assert not a['xy'][~a['cal']].any()
    h=optics(a,a['shift'])
    a0=make(a,a['shift'],base,'align')
    m=make(a,a['shift'],base,'multi')
    return dict(dual=base,multi=m,align=a0,high=h,aug=h,velocity=h,slow=m,tracking=m)


def run(short,a):
    p=DualPool.__new__(DualPool)
    p.a=a
    cuda=lambda v:torch.as_tensor(v,device='cuda')
    v=np.where(a['split']==1)[0]
    c=np.where(a['cal'])[0]
    assert len(v)==41969 and len(c)==829
    p.patch=cuda(a['patch'])
    link,clock=links(a)
    assert (a['split'][link[v]]==1).all()
    p.link=cuda(link)
    gd=views(a)
    log={}
    allcal={}
    blind={}
    for path in sorted(G.glob('*/final.pt')):
        key=path.parent.name
        r=json.loads((path.parent/'run.json').read_text())
        arm,s=r['arm'],r['seed']
        if arm not in gd:continue
        p.geom=cuda(gd[arm])
        typ=Binocular
        if arm in ('tracking','velocity'):
            track(p)
            typ=Predictive
        elif arm=='slow':extend(p)
        else:p.k,p.dt,p.live=map(cuda,z.windows(a))
        torch.manual_seed(s)
        m=typ(arm,gd[arm].shape[1])
        assert r['training_users']==TRAIN and r['validation_users']==VAL and r['frozen']==0
        assert len(r['history'])==r['epoch'] and sum(r['by_user'])==r['train_targets']
        assert z.fingerprint(m)==r['initial']
        fit=torch.load(path,map_location='cpu',weights_only=True)
        assert all(not torch.equal(w,fit['state'][k]) for k,w in m.named_parameters())
        m.load_state_dict(fit['state'])
        assert z.fingerprint(m)==r['final']!=r['initial']
        m.cuda().eval()
        y=lambda ids:unit(.5*(z.predict(m,p,ids)+z.predict(m,p,ids,mirror=1)))
        cc=y(c)
        allcal[key]=cc
        if short:
            x=y(v)
            blind[key+'.val']=x
            blind[key+'.cal']=cc
            log[key]=dict(initialization=True,pred=hashlib.sha256(x).hexdigest(),
                  cal=hashlib.sha256(cc).hexdigest(),weight=digest(path))
            prior=path.parent/'pred.npz'
            if prior.exists():
                with np.load(prior) as f:
                    err=max(float(angle(x,f['val']).max()),float(angle(cc,f['cal']).max()))
                log[key]['max_angle_deg']=err
                print(key,'max angle change',err,flush=True)
                assert err<.02
            else:np.savez_compressed(prior,val=x,cal=cc)
    if short:
        blind.update({name:a[name][v] for name in ('user','eye','index','ts')})
        blind.update({'cal_'+name:a[name][c] for name in ('user','eye','ts','xy')})
        np.savez(G/'blind.npz',**blind)
        if (G/'replay.json').exists():
            ref=json.loads((G/'replay.json').read_text())
            print('Verified predictions',sum(ref[k]['pred']==log[k]['pred'] for k in ref),'/',len(ref))
            if set(ref)<set(log):
                assert all(ref[k]['pred']==log[k]['pred'] for k in ref)
                save(G/'replay.json',log)
        else:save(G/'replay.json',log)
    else:np.savez_compressed(G/'extended_cal.npz',**allcal)


if __name__=='__main__':
    torch.set_num_threads(2)
    x=[stream(u,j) for u in VAL for j in (0,1)]
    a={k:np.concatenate([y[k] for y in x]) for k in x[0]}
    keep=a['cal']|(a['split']==1)
    run(True,{k:v[keep] for k,v in a.items()})
    run(False,a)

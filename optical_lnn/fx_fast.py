"""Re-evaluate the trained LNNs with the most recent independent binocular view."""
from cc_train import *
from cc_stretch import start,Adaptive
from cc_fuse import setup_new,AnchorSpeed
from cc_noise import noise
from st_train import meta_only

FX=HERE/'fixation'
A=(7201,7202,7203)
B=(7301,7302,7303)

def input_data(fresh=False):
    a=val_data(fresh)
    if fresh:
        from cc_optical import calc
        from cc_ellipse import geom
        from cc_wide import context
        from cc_refine import inputs
        x=calc(a)
        m=inputs(a,x)
        for k,v in np.load(DEST/'shift_keys.npz').items():np.testing.assert_allclose(m[k],v,atol=1e-6,rtol=0.)
        limb=geom(a,x)
        wide=context(a)
    else:
        limb=np.load(DEST/'val_ell.npy')
        wide=np.load(DEST/'val_wide.npy')
    return a,limb,wide

def getpool(data,arm):
    from cc_relative import relative,AnchorPool,build_anchors
    a,limb,wide=data
    g=limb if arm=='stretch' else relative(a,limb)
    q=build_anchors(pool(a,g,cls=AnchorPool))
    if arm=='stretch':q.patch=cuda(wide)
    assert not a['xy'][~a['cal']].any()
    return q

def load(model,d):
    assert json.loads((d/'run.json').read_text())['weight']==digest(d/'trained.pt')
    model.load_state_dict(torch.load(d/'trained.pt',weights_only=True))

def run(fresh=False,all_modes=False):
    torch.set_num_threads(2)
    m=meta_only()
    data=input_data(fresh)
    arrays={}
    for arm,typ in [('speed',AnchorSpeed),('stretch',Adaptive)]:
        q=getpool(data,arm)
        for k,v in meta(q).items():np.testing.assert_array_equal(m[k],v)
        net=typ(arm,q.geom.shape[1]).cuda()
        historical=q.k
        current=historical[:,-1:].expand_as(q.k).contiguous()
        for i in (*A,*B):
            load(net,DEST/f'{arm}_{i}')
            for mode in ['instant','history'] if all_modes else ['instant']:
                q.k=current if mode=='instant' else historical
                arrays[(mode,arm,i)]=predict(net,q)
        print('done',arm,flush=True)
    assert not data[0]['xy'][~data[0]['cal']].any()
    return arrays

def combine(arrays):
    m=meta_only()
    out={}
    for mode in set(k[0] for k in arrays):
        for name,seeds in [('A',A),('B',B),('AB',(*A,*B))]:
            sel=[arrays[(mode,arm,i)] for arm in ('speed','stretch') for i in seeds]
            v,c=[unit(np.mean([b[k] for b in sel],0)) for k in ('v','c')]
            out[mode+'_'+name]=noise(v,c,m)
    return out

if __name__=='__main__':
    FX.mkdir(exist_ok=True)
    np.savez_compressed(FX/'tracks.npz',**combine(run(all_modes=True)))

"""Generate training-user inputs for the continuous temporal fusion readout."""
from fs_fit import *
from fs_gate import Motion
from fs_legacy import project
from cc_train import unit

def run():
    torch.set_num_threads(2)
    p=train_only('Gated')
    a=p.a
    events=p.ev
    del p.ev
    parts={}
    ids=np.arange(len(a['user']))
    for name,cls in [('LNN',Spectrum),('Gated',Motion)]:
        if name=='Gated':p.ev=events
        values=[]
        for seed in [9501,9502]:
            d=RUN/f'{name}_{seed}'
            check()
            net=cls(name,p.geom.shape[1]).cuda()
            net.load_state_dict(torch.load(d/'net.pt',weights_only=True))
            assert z.fingerprint(net)==json.loads((d/'done.json').read_text())['final']
            vals=unit(z.predict(net,p,ids)+z.predict(net,p,ids,mirror=1))
            values.append(vals)
            print(name,seed,vals.shape,flush=True)
        parts[name]=project(unit(np.mean(values,axis=0)))
    d=RUN/'inputs';d.mkdir(exist_ok=True)
    np.savez_compressed(d/'train.npz',**{k:a[k]for k in ('user','eye','ts','index')},**parts)

if __name__=='__main__':run()

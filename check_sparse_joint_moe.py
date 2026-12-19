"""CPU correctness check on real TRAIN windows; no accuracy selection or CUDA."""
from pathlib import Path
from copy import deepcopy
import json
import numpy as np
import torch
from joint_user_batches import JointPacketIF
from sparse_joint_moe import SparsePacketIF
from prepare_full_training import read, save

R = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(1); torch.manual_seed(3407)
    root = R/'experiments/full_real_hybrid_E_joint_users'
    inv = read(root/'cache_inventory.json')['entries']
    parts=[]; starts=[]; ends=[]; contexts=[]; ages=[]; offset=0; users=[]
    for meta in [m for m in inv if m['role']=='train'][::6]:
        p = Path(meta['path'])
        with np.load(p/'queries.npz', allow_pickle=False) as z: d=dict(z)
        packets = np.load(p/'packets.npy', mmap_mode='r')
        a,b = map(int, d['windows'][0,:2]); qi=np.flatnonzero(d['window_id']==0)
        parts.append(torch.from_numpy(np.array(packets[a:b])).float())
        starts.extend([offset]*len(qi)); ends.extend((d['packet_end'][qi]-a+offset).tolist())
        contexts.append(torch.from_numpy(d['context'][qi])); ages.append(torch.from_numpy(d['age'][qi]))
        offset+=b-a; users.append(meta['user'])
    x=torch.cat(parts); st=torch.tensor(starts); en=torch.tensor(ends); ctx=torch.cat(contexts); age=torch.cat(ages)
    ck=torch.load(root/'best.pt', map_location='cpu', weights_only=False)
    base=JointPacketIF(); base.load_state_dict(ck['model'])
    model=SparsePacketIF(); model.warm_start(ck['model'])
    expected,_=base.endpoint(x,st,en,ctx,age)
    got,_=model.endpoint(x,st,en,ctx,age)
    # Different expert sub-batch sizes select different FP32 GEMM reduction orders.
    warm_max_abs=float((got-expected).detach().abs().max())
    torch.testing.assert_close(got,expected,atol=1e-5,rtol=1e-4)
    zero,_=model.endpoint(x,st,en,ctx,age,ablate=True); assert not zero.any()
    changed=x.clone(); changed[en[0]:]+=2.
    before,_=model.endpoint(x,st,en,ctx,age)
    after,_=model.endpoint(changed,st,en,ctx,age)
    torch.testing.assert_close(before[0],after[0],atol=0,rtol=0)
    # Force expert 2; hooks prove the other three networks are not evaluated.
    with torch.no_grad():
        model.router[-1].weight.zero_(); model.router[-1].bias.fill_(-100); model.router[-1].bias[2]=100
    calls=[0]*4
    def hook(i):
        def record(*args): calls[i]+=1
        return record
    handles=[e.register_forward_hook(hook(i)) for i,e in enumerate(model.experts)]
    model.endpoint(x,st,en,ctx,age)
    for h in handles:h.remove()
    assert calls==[0,0,2,0],calls
    # Restore a non-saturated router, exercise the shared current, chosen heads and router.
    torch.manual_seed(3408); model=SparsePacketIF(); model.warm_start(ck['model'])
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    delta,_=model.endpoint(x,st,en,ctx,age)
    loss=(delta-torch.tensor([.5,-.25])).square().mean()+.001*model.balance_loss
    loss.backward()
    for name in ['current','router']:
        grads=[p.grad for p in getattr(model,name).parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum().item() for g in grads)>0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    opt.step(); restored=SparsePacketIF(); restored.load_state_dict(deepcopy(model.state_dict()))
    torch.testing.assert_close(model.endpoint(x,st,en,ctx,age)[0],restored.endpoint(x,st,en,ctx,age)[0],atol=0,rtol=0)
    save(R/'experiments/sparse_joint_moe_preflight.json',dict(passed=True,TRAIN_users_checked=users,
        CPU_only=True,trained_accuracy_result=False,warm_start_max_native_pixel_difference=warm_max_abs,
        checks=['cloned experts preserve converged shared output within FP32 GEMM tolerance',
        'zero events exactly hold anchor','future packets cannot change previous query',
        'inactive experts not executed','finite nonzero shared-current/router gradients',
        'optimizer update and checkpoint reload consistent'],budget=model.budget(),test_opened=False))
    print(json.dumps(dict(passed=True,budget=model.budget(),users=users)))

if __name__=='__main__':main()

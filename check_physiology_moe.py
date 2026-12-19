"""Bounded correctness test on real TRAIN windows before complete training."""
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from prepare_full_training import read,save
from joint_user_batches import JointPacketIF
from physiology_joint_moe import PhysiologyPacketIF,motion_soft_targets,route_loss
R=Path(__file__).resolve().parent

def main():
    torch.set_num_threads(1);torch.manual_seed(3407)
    root=R/'experiments/full_real_hybrid_E_joint_users'
    inv=read(root/'cache_inventory.json')['entries']
    parts=[];starts=[];ends=[];contexts=[];ages=[];offset=0
    for m in [m for m in inv if m['role']=='train'][::6]:
        p=Path(m['path'])
        with np.load(p/'queries.npz') as z:d=dict(z)
        raw=np.load(p/'packets.npy',mmap_mode='r');a,b=map(int,d['windows'][0,:2]);qi=np.flatnonzero(d['window_id']==0)
        parts.append(torch.from_numpy(np.array(raw[a:b])).float());starts.extend([offset]*len(qi));ends.extend((d['packet_end'][qi]-a+offset).tolist())
        contexts.append(torch.from_numpy(d['context'][qi]));ages.append(torch.from_numpy(d['age'][qi]));offset+=b-a
    x=torch.cat(parts);st=torch.tensor(starts);en=torch.tensor(ends);ctx=torch.cat(contexts);age=torch.cat(ages)
    ck=torch.load(root/'best.pt',map_location='cpu',weights_only=False)
    base=JointPacketIF();base.load_state_dict(ck['model']);model=PhysiologyPacketIF();model.warm_start(ck['model'])
    expected,_=base.endpoint(x,st,en,ctx,age);got,_=model.endpoint(x,st,en,ctx,age)
    torch.testing.assert_close(expected,got,atol=1e-5,rtol=1e-4)
    zero,_=model.endpoint(x,st,en,ctx,age,ablate=True);assert not zero.any()
    before,_=model.endpoint(x,st,en,ctx,age);route_before=model.motion_logits[0].detach().clone()
    changed=x.clone();changed[en[0]:]+=2
    after,_=model.endpoint(changed,st,en,ctx,age)
    # Future route changes can change expert GEMM batch shape and FP32 rounding.
    # The router itself must remain bit-identical; output uses FP32 tolerance.
    causal_max_abs=float((before[0]-after[0]).detach().abs().max())
    torch.testing.assert_close(before[0],after[0],atol=1e-5,rtol=1e-4)
    torch.testing.assert_close(route_before,model.motion_logits[0],atol=0,rtol=0)
    target=motion_soft_targets(torch.linspace(0,100,len(en)));assert (target.sum(1)-1).abs().max()<1e-6
    delta,_=model.endpoint(x,st,en,ctx,age)
    loss=delta.square().mean()+.02*route_loss(model.motion_logits,target,torch.ones(3));loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert sum(p.grad.abs().sum().item() for p in model.router.parameters() if p.grad is not None)>0
    with torch.no_grad():
        model.router[-1].weight.zero_();model.router[-1].bias.fill_(-100);model.router[-1].bias[1]=100
    calls=[0]*3
    def hook(i):
        def record(*args):calls[i]+=1
        return record
    handles=[m.register_forward_hook(hook(i)) for i,m in enumerate(model.experts)]
    model.endpoint(x,st,en,ctx,age)
    for h in handles:h.remove()
    assert calls==[0,2,0]
    restored=PhysiologyPacketIF();restored.load_state_dict(deepcopy(model.state_dict()))
    torch.testing.assert_close(model.endpoint(x,st,en,ctx,age)[0],restored.endpoint(x,st,en,ctx,age)[0],atol=0,rtol=0)
    save(R/'experiments/physiology_L_preflight.json',dict(passed=True,real_TRAIN_queries=len(en),CPU_only=True,
        checks=['E warm-output parity','causal prediction within FP32 GEMM tolerance and bit-exact causal router','zero events exact hold','finite route gradients','only selected expert executes','reload parity'],causal_max_native_coordinate_roundoff=causal_max_abs,budget=model.budget()))
    print(dict(passed=True,budget=model.budget()),flush=True)

if __name__=='__main__':main()

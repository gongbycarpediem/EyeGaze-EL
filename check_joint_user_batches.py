"""Check real TRAIN coverage, cross-user batching, attached CAL and gradients."""
from pathlib import Path
import importlib,json
import numpy as np
import torch
from prepare_full_training import read,save
from joint_user_batches import JointWindows,JointPacketIF,mixed_ray

R=Path(__file__).resolve().parent


def main():
    torch.set_num_threads(1);torch.manual_seed(3407)
    hy=importlib.import_module('train_full_hybrid_context_warm')
    em=read(hy.OUT/'cache_inventory.json')['entries']
    jm=read(R/'experiments/full_real_hybrid_J_gated/cache_inventory.json')['entries']
    for e,j in zip(em,jm):
        for key in ['user','eye','role','packets','queries','windows']:
            assert e[key]==j[key],(key,e[key],j[key])
    streams=[hy.Stream(m) for m in em if m['role']=='train']
    pool=JointWindows(streams)
    order=pool.order(np.random.default_rng(3407));desc=pool.describe_order(order,64)
    assert pool.total_packets==26931524 and pool.total_queries==236047
    assert set(pool.users)=={1,*range(4,21)} and desc['mixed_batches']==desc['batches']
    ids=order[:64];b=pool.batch(ids)
    lookup={(s.meta['user'],s.meta['eye']):s for s in streams};parts=[]
    for wid in ids:
        s=lookup[(int(pool.users[wid]),int(pool.eyes[wid]))]
        parts.append(s.batch([int(pool.local_ids[wid])]))
    torch.testing.assert_close(b['packets'],torch.cat([p['packets'] for p in parts]),rtol=0,atol=0)
    for key in ['context','center','age','geometry_target']:
        torch.testing.assert_close(b[key],torch.cat([p[key] for p in parts]),rtol=0,atol=0)
    expected=torch.cat([hy.ray(p['geometry_target'],p) for p in parts])
    torch.testing.assert_close(b['target'],expected,rtol=2e-5,atol=2e-6)
    center=(b['center']+torch.tensor([.3,-.2],device='cuda')).detach().requires_grad_(True)
    ray=mixed_ray(center,b);probe=torch.randn_like(ray);(ray*probe).sum().backward();grad=center.grad.clone()
    cp=center.detach().clone().requires_grad_(True);offset=0;terms=[]
    for part in parts:
        n=len(part['center']);terms.append(hy.ray(cp[offset:offset+n],part));offset+=n
    reference=torch.cat(terms);(reference*probe).sum().backward()
    torch.testing.assert_close(ray,reference,rtol=2e-5,atol=2e-6)
    torch.testing.assert_close(grad,cp.grad,rtol=1e-4,atol=2e-6)
    # Quadratic fallback also remains attached to its own query.
    fallback=dict(b);fallback['sphere_valid']=torch.zeros_like(b['sphere_valid'])
    from train_full_anchor import tensor_ray
    torch.testing.assert_close(mixed_ray(center,fallback),tensor_ray(center,b['mean'],b['scale'],b['weight']))
    model=JointPacketIF().cuda();model.load_state_dict(torch.load(hy.OUT/'best.pt',map_location='cuda',weights_only=False)['model'])
    delta,_=model.endpoint(b['packets'],b['starts'],b['ends'],b['context'],b['age'])
    independent=torch.cat([model.endpoint(p['packets'],p['starts'],p['ends'],p['context'],p['age'])[0] for p in parts])
    torch.testing.assert_close(delta,independent,rtol=2e-4,atol=2e-4)
    loss=(mixed_ray(b['center']+delta,b)-b['target']).square().mean();loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    report=dict(passed=True,full_TRAIN_packets=pool.total_packets,full_TRAIN_queries=pool.total_queries,
        train_users=sorted(set(pool.users.tolist())),global_epoch_order=desc,
        first_batch_users=sorted(set(pool.users[ids].tolist())),checks=[
        'E/J complete cache window counts match','every TRAIN window exactly once per global epoch',
        'all optimizer batches contain multiple users','mixed raw N16 packets/query order equal original windows',
        'per-query sphere/quad CAL matches isolated calculation and gradients',
        'mixed SNN outputs match independent-window outputs','shared-model loss gradients finite'],test_opened=False)
    save(R/'experiments/joint_users_preflight.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()

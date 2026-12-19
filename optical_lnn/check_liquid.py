"""Verify CUDA graph updates against eager training on a learned LNN and real TRAIN data."""
from copy import deepcopy
import torch
from fit_liquid import BATCH, HERE, Step, save
from optical_data import Data, SOURCE
from liquid_optical import Liquid, Spec, GPUData


def main():
    torch.set_num_threads(2)
    d=Data(SOURCE.resolve())
    gpu=GPUData(d,SOURCE,lambda:None)
    weights=torch.load(HERE/"liquid_runs/crop4_3407/best.pt",map_location="cpu",weights_only=True)
    spec=Spec(**weights["spec"])
    gpu.window(spec.length)
    eager=Liquid(spec).cuda()
    eager.load_state_dict(weights["model"])
    captured=deepcopy(eager)
    update=Step(captured,gpu)
    opts=[torch.optim.AdamW(m.parameters(),lr=2e-4,fused=True) for m in (captured,eager)]
    order=torch.randperm(len(gpu.train),generator=torch.Generator().manual_seed(3411)).cuda()
    result=[]
    for t,n in enumerate((BATCH,BATCH,len(order)%BATCH)):
        ranks=order[t*BATCH:(t+1)*BATCH]
        update.ranks.copy_(ranks)
        update.keep.fill_(True)
        update.keep[n:]=False
        update.graph.replay()
        eager.zero_grad(set_to_none=True)
        ids=gpu.train[ranks]
        inputs=gpu.inputs(ids,spec)
        center=eager(*inputs)
        loss=gpu.loss(center,ranks, update.keep)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(eager.parameters(),5.)
        # Also compare with F500's original objective on actual, unpadded
        # rows, removing only its constant quality term for frozen quality.
        b=d.target(ids[:n].cpu(),"cuda")
        q=gpu.base[ids[:n],50:].clamp_min(1e-12).log()
        w=d.qweight.cuda()
        f500=d.f500.objective(dict(center=center[:n].detach(),quality=q),b,w)
        f500-=.3*torch.nn.functional.cross_entropy(q,b["quality"].long(),weight=w)
        torch.testing.assert_close(loss.detach(),f500,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(loss.detach(),update.loss,atol=1e-6,rtol=1e-5)
        pairs=list(zip(eager.parameters(),captured.parameters()))
        for a,b in pairs:
            torch.testing.assert_close(a.grad,b.grad,rtol=1e-5,atol=2e-6)
        for opt in opts:opt.step()
        err=max(float((a-b).abs().max().detach()) for a,b in pairs)
        assert err < 2e-6
        result.append(dict(real_rows=n,loss=float(update.loss),f500=float(f500),
                           max_param_diff=err))
    save(HERE/"cuda_check.json",dict(passed=True,training_only=True,checks=result))
    print(result)


if __name__=="__main__":
    main()

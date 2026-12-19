"""Fit one optical-only experiment on CUDA, resuming after complete epochs."""
from copy import deepcopy
from dataclasses import asdict
import json
import time
import torch

from fit_optical import HERE, save, action
from optical_data import TRAIN, VAL, HASHES, LEGACY_HASH, digest
from liquid_optical import Liquid, IMAGE_SHA

BATCH = 512
LR = 2e-4


@torch.no_grad()
def validate(model, gpu, poll, path=None):
    model.eval()
    preds = []
    for i, ids in enumerate(gpu.d.va.split(BATCH)):
        if i % 32 == 0:
            poll()
        preds.append(model(*gpu.inputs(ids.cuda(), model.spec)))
    return gpu.d.score(torch.cat(preds).cpu(),gpu.d.x[gpu.d.va,50:],path)


class Step:
    """Replay only the loss and gradients. Adam and all its LR/state changes are eager."""
    def __init__(self, model, gpu):
        model.train()
        self.ranks = torch.arange(BATCH,device="cuda")
        self.keep = torch.ones(BATCH,dtype=torch.bool,device="cuda")
        def backward():
            pred = model(*gpu.inputs(gpu.train[self.ranks],model.spec))
            loss = gpu.loss(pred, self.ranks, self.keep)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),5., foreach=True)
            return loss.detach(), norm
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for i in range(3):
                model.zero_grad(set_to_none=True)
                expected,_ = backward()
        torch.cuda.current_stream().wait_stream(s)
        grads = [p.grad.clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.loss, self.norm = backward()
        # Warmups have no optimizer step. Detect accumulated/stale gradients.
        for _ in range(2):
            self.graph.replay()
            torch.testing.assert_close(self.loss,expected)
            for p,g in zip(model.parameters(),grads):
                torch.testing.assert_close(p.grad,g,atol=2e-6,rtol=1e-4)

    def epoch(self,opt,order,poll):
        self.keep.fill_(True)
        total = torch.zeros((),device="cuda")
        max_norm = torch.zeros_like(total)
        seen = 0
        for n, ranks in enumerate(order.cuda().split(BATCH)):
            self.ranks[:len(ranks)].copy_(ranks)
            if len(ranks) < BATCH:
                self.keep[len(ranks):] = False
            self.graph.replay()
            max_norm = torch.maximum(max_norm, self.norm)
            total.add_(self.loss,alpha=len(ranks))
            if n % 64 == 0 or seen+len(ranks)==len(order):
                if not (total.isfinite() & max_norm.isfinite()).item():
                    raise FloatingPointError("Nonfinite loss/gradient, previous checkpoint retained")
                poll()
            opt.step()
            seen += len(ranks)
        assert seen == 261663
        return total.item()/seen, max_norm.item()


def fit(gpu,folder,spec,seed,poll,publish):
    poll()
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed)
    gpu.window(spec.length)
    model=Liquid(spec).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.0001,fused=True)
    ck=folder/"last.pt"
    protocol=dict(arm=folder.name,spec=asdict(spec),seed=seed,train=TRAIN,val=VAL,
                  frames=[261663,41969],known=[237217,39020],test_opened=False,hashes=HASHES,
                  legacy_mask=LEGACY_HASH,image=IMAGE_SHA,device="cuda",torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(0),parameters=sum(p.numel() for p in model.parameters()),
                  batch=BATCH,lr=LR,quality="frozen",selection="all_deg",patience=5,halvings=5,
                  code={name:digest(HERE/name) for name in (
                      "fit_liquid.py","liquid_optical.py","optical_data.py","fit_optical.py","temporal_head.py")})
    folder.mkdir(exist_ok=True)
    log=folder/"protocol.json"
    if log.exists() and json.loads(log.read_text()) != protocol:
        raise ValueError(f"Resume protocol mismatch: {folder}")
    if not log.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    if (folder/"complete.json").exists():
        return json.loads((folder/"complete.json").read_text())
    save(log,protocol)
    state=dict(history=[],best=None,bad=0,halves=0,action="continue")
    if ck.is_file():
        state=torch.load(ck,map_location="cpu",weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        gen.set_state(state["order"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
    if state["action"] not in ("converged","design_stop"):
        update=Step(model,gpu)
    while state["action"] not in ("converged","design_stop"):
        start=time.perf_counter()
        epoch=len(state["history"])+1
        model.train()
        order=torch.randperm(len(gpu.d.tr),generator=gen)
        counts=torch.bincount(gpu.d.y["user"][gpu.d.tr[order]])
        assert torch.equal(counts,gpu.d.counts)
        loss,norm=update.epoch(opt,order,poll)
        val=validate(model,gpu,poll)
        score=val["all_deg"]
        a=state["action"]=action(score,state)
        if a=="improved":
            state["best"]=dict(epoch=epoch,score=score,model=deepcopy(model.state_dict()),
                               optimizer=deepcopy(opt.state_dict()))
        elif a=="rollback":
            model.load_state_dict(state["best"]["model"])
            opt.load_state_dict(deepcopy(state["best"]["optimizer"]))
            for group in opt.param_groups:
                group["lr"]=LR*.5**state["halves"]
        row=dict(epoch=epoch,seen=len(order),updates=(len(order)+BATCH-1)//BATCH,
                 by_user={str(u):int(counts[u]) for u in TRAIN},loss=loss,max_norm=norm,
                 val=val,seconds=time.perf_counter()-start,lr_next=opt.param_groups[0]["lr"],
                 action=a,halves=state["halves"])
        state["history"].append(row)
        state.update(model=model.state_dict(),optimizer=opt.state_dict(),order=gen.get_state(),
                     rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
        save(ck,state)
        save(folder/"history.json",state["history"])
        best=state["best"]
        publish(epoch=epoch,seconds=row["seconds"],last_deg=score,last_action=a,
                best_epoch=best["epoch"] if best else None,best_deg=best["score"] if best else None)
        print(folder.name,epoch,round(score,6),round(row["seconds"],2),a,flush=True)
    if state["action"]=="design_stop":
        raise SystemExit(f"Design stopped at {folder}")
    best=state["best"]
    model.load_state_dict(best["model"])
    replay=validate(model,gpu,poll,folder/"predictions.npz")
    if abs(replay["all_deg"]-best["score"])>1e-5:
        raise ValueError("Best replay mismatch")
    save(folder/"best.pt",dict(model=model.state_dict(),spec=asdict(spec),mean=gpu.d.mean,
                               scale=gpu.d.scale,seed=seed,epoch=best["epoch"]))
    result=dict(arm=folder.name,spec=asdict(spec),seed=seed,epochs=len(state["history"]),
                best_epoch=best["epoch"],selected=replay,test_opened=False)
    save(folder/"complete.json",result)
    return result

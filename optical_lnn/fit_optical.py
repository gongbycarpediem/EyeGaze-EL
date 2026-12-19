"""Opt-in optical training. One seed, sequential arms, resume at complete epochs."""
import argparse
from copy import deepcopy
import json
import math
import msvcrt
from pathlib import Path
import time

import torch

from optical_data import Data, HASHES, LEGACY_HASH, SOURCE, TRAIN, VAL, digest
from temporal_head import ARMS, Head, MAX_LEN

HERE = Path(__file__).resolve().parent
BATCH = 64


def stop(root, dest):
    for folder in (root, root.parent, dest, HERE):
        for name in ("STOP", "STOP.txt", "STOP_TRAINING", "STOP_TRAINING.txt"):
            if (folder / name).exists():
                raise SystemExit(f"Training paused by {folder / name}")


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".json":
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    else:
        torch.save(value, tmp)
    # Short-lived readers of the progress files can hold a Windows share lock.
    for attempt in range(10):
        try:
            tmp.replace(path)
            break
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(min(.02 * 2**attempt, .25))


def action(score, state):
    if not math.isfinite(score) or score >= 10.:
        return "design_stop"
    if state["best"] is None or score < state["best"]["score"] - 1e-4:
        state["bad"] = 0
        return "improved"
    state["bad"] += 1
    if state["bad"] < 5:
        return "continue"
    if state["halves"] == 5:
        return "converged"
    state["bad"] = 0
    state["halves"] += 1
    return "rollback"


@torch.inference_mode()
def validate(model, data, device, poll, file=None):
    model.eval()
    centers, probs = [], []
    for j, i in enumerate(data.va.split(BATCH)):
        if j % 50 == 0:
            poll()
        out = model(*data.inputs(i, device))
        centers.append(out["center"].cpu())
        probs.append(out["quality"].softmax(1).cpu())
    return data.score(torch.cat(centers), torch.cat(probs), file)


def fit(data, folder, arm, seed, device, poll, one_epoch=False):
    poll()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    shared = dict(train=TRAIN, val=VAL, frames=[len(data.tr), len(data.va)], test_opened=False,
                  inputs="frozen optical VisionSSM epoch 27", source_hashes=HASHES,
                  legacy_mask=LEGACY_HASH, head_seed=seed, arm=arm, batch=BATCH,
                  max_length=MAX_LEN, repeat_current_image=arm == "current", device=device,
                  source_code={name: digest(HERE / name) for name in (
                      "temporal_head.py", "optical_data.py", "fit_optical.py")},
                  torch=str(torch.__version__), selection="all_deg", high_threshold=data.high)
    folder.mkdir(parents=True, exist_ok=True)
    protocol = folder / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != shared:
        raise ValueError(f"Incompatible resume in {folder}")
    if not protocol.exists() and any(folder.iterdir()):
        raise ValueError(f"Unknown files in {folder}")
    if (folder / "complete.json").exists():
        return
    save(protocol, shared)
    model = Head(arm, data.mean, data.scale).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    weight = data.qweight.to(device)
    # One atomic file holds the best AND latest states. A crash cannot split the two.
    state = dict(best=None, bad=0, halves=0, history=[], action="continue")
    last = folder / "last.pt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        gen.set_state(state["order_rng"])
        torch.set_rng_state(state["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
    while state["action"] not in ("converged", "design_stop"):
        start = time.perf_counter()
        epoch = len(state["history"]) + 1
        model.train()
        order = data.tr[torch.randperm(len(data.tr), generator=gen)]
        total, seen = 0., 0
        for j, i in enumerate(order.split(BATCH)):
            if j % 50 == 0:
                poll()
            opt.zero_grad(set_to_none=True)
            pred = model(*data.inputs(i, device))
            loss = data.f500.objective(pred, data.target(i, device), weight)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss, {arm}, epoch {epoch}, batch {j}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(i)
            seen += len(i)
        counts = torch.bincount(data.y["user"][order])
        if seen != len(data.tr) or not torch.equal(counts, data.counts):
            raise ValueError("Incomplete epoch")
        metrics = validate(model, data, device, poll)
        score = metrics["all_deg"]
        a = state["action"] = action(score, state)
        if a == "improved":
            state["best"] = dict(epoch=epoch, score=score, model=deepcopy(model.state_dict()),
                                 optimizer=deepcopy(opt.state_dict()))
        if a == "rollback":
            model.load_state_dict(state["best"]["model"])
            # Deep copy avoids modifying the saved Adam moments in subsequent steps.
            opt.load_state_dict(deepcopy(state["best"]["optimizer"]))
            for group in opt.param_groups:
                group["lr"] = .001 * .5 ** state["halves"]
        row = dict(epoch=epoch, action=a, halves=state["halves"], lr_next=opt.param_groups[0]["lr"],
                   loss=total/seen, seconds=time.perf_counter()-start, seen=seen,
                   by_user={str(u): int(counts[u]) for u in TRAIN}, val=metrics)
        state["history"].append(row)
        state.update(model=model.state_dict(), optimizer=opt.state_dict(), order_rng=gen.get_state(),
                     rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if device=="cuda" else None)
        save(last, state)
        save(folder / "history.json", state["history"])
        print(f"{arm} seed={seed} epoch={epoch} deg={score:.6f} {a}", flush=True)
        if one_epoch and a not in ("converged", "design_stop"):
            return
    if state["action"] == "design_stop":
        raise SystemExit(f"Design stop at {folder}")
    model.load_state_dict(state["best"]["model"])
    selected = validate(model, data, device, poll, folder / "predictions.npz")
    if abs(selected["all_deg"] - state["best"]["score"]) > 1e-5:
        raise ValueError("Best checkpoint replay failed")
    save(folder / "best.pt", dict(model=model.state_dict(), arm=arm, seed=seed))
    save(folder / "complete.json", dict(epoch=state["best"]["epoch"], selected=selected,
                                        epochs=len(state["history"]), test_opened=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", action="store_true", required=True)
    p.add_argument("--seed", type=int, choices=(3407, 3408, 3409), required=True)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--output", type=Path, default=HERE/"runs")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    root, dest = args.source.resolve(), args.output.resolve()
    if dest.is_relative_to(root.parent):
        raise SystemExit("Outputs must be outside the original research directories.")
    def poll():
        stop(root, dest)
    poll()
    torch.set_num_threads(2)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA PyTorch required for --device cuda")
        torch.cuda.set_per_process_memory_fraction(.25)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/"fit.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        data = Data(root)
        print("Frozen VisionSSM", data.baseline(), flush=True)
        for arm in args.arms:
            fit(data, dest/f"{arm}_{args.seed}", arm, args.seed, args.device, poll)


if __name__ == "__main__":
    main()

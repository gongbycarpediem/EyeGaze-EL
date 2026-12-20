"""Train the five-layer spatial fusion baseline on the 40-record Speck split."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from events_io import read_events, read_labels, split_ids, surfaces
from model import SpatialFusion, forward_batch, load_model


def prepare(root, device, batch_size):
    # Allocate once. The original 43,479 surfaces take about 2.65 GiB in float16.
    folders = [root / f"record_{i:03}" for i in range(1, 41)]
    labels = [read_labels(folder) for folder in folders]
    meta = np.concatenate([np.column_stack((np.full(len(a), i), a))
                           for i, a in enumerate(labels, start=1)])
    images = torch.empty((len(meta), 2, 128, 128), dtype=torch.float16, device=device)
    offset = 0
    for folder, a in zip(folders, labels):
        events = read_events(folder / "events.csv")
        for batch in surfaces(events, a[:, 0], device, batch_size):
            images[offset:offset + len(batch)].copy_(batch)
            offset += len(batch)
    splits = [torch.as_tensor(np.flatnonzero(np.isin(meta[:, 0], ids)), device=device)
              for ids in split_ids()]
    xy = torch.as_tensor(meta[:, 2:4], device=device, dtype=torch.float32)
    return meta, images, xy, splits


@torch.no_grad()
def infer(model, images, indices, batch_size):
    model.eval()
    return torch.cat([forward_batch(model, images[j]) for j in indices.split(batch_size)])


def train(root, out, device, epochs=16, batch_size=128, seed=42):
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    out.mkdir(parents=True, exist_ok=True)
    name = f"fusion{seed}"
    checkpoint, table, report = [out / (name + suffix) for suffix in (".pt", ".csv", ".json")]
    if any(p.exists() for p in (checkpoint, table, report)):
        raise FileExistsError(f"Choose another --out directory to preserve {name} results")

    meta, images, xy, (tr, va, te) = prepare(root, device, batch_size)
    print(f"train={len(tr)} val={len(va)} test={len(te)}", flush=True)
    torch.manual_seed(seed)
    model = SpatialFusion().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006)
    history = []
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        order = tr[torch.randperm(len(tr), device=device)]
        for j in order.split(batch_size):
            pred = forward_batch(model, images[j])
            loss = F.smooth_l1_loss(pred.float(), xy[j], beta=3)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val = (infer(model, images, va, batch_size) - xy[va]).norm(dim=1).mean().item()
        if not np.isfinite(val):
            raise FloatingPointError("Non-finite validation error")
        history.append(val)
        if val < best:
            best = val
            torch.save(model.state_dict(), checkpoint)
        print(f"epoch={epoch} validation_px={val:.5f}", flush=True)

    model = load_model(checkpoint, device)
    pred = infer(model, images, te, batch_size)
    err = (pred - xy[te]).norm(dim=1)
    rows = np.column_stack((meta[te.cpu().numpy()], pred.cpu().numpy(), err.cpu().numpy()))
    np.savetxt(table, rows, delimiter=",", fmt="%.10g", comments="",
               header="record,t_us,x,y,predx,predy,error")
    stats = dict(seed=seed, epochs=epochs, batch_size=batch_size, val=history,
                 best_epoch=history.index(best) + 1, mean=err.mean().item())
    report.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"best_epoch={stats['best_epoch']} test_px={stats['mean']:.5f}", flush=True)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(4)
    train(args.data, args.out, args.device, args.epochs, args.batch_size, args.seed)

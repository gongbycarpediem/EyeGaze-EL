"""CPU preflight. No fitted heads are scored on VAL or saved."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from optical_data import Data, SOURCE, TRAIN, VAL, TEST
from temporal_head import ARMS, Head, windows
from fit_optical import validate


def test_windows():
    # Exercise changes of user, eye, role, omitted index, clock reset and long gap.
    meta = dict(user=[1,1,1,4,4,4,4,4,4], eye=[0,0,0,0,1,1,1,1,1],
                split=[0,0,0,0,0,1,1,1,1], index=[2,3,5,6,7,8,9,10,11],
                timestamp=[0,40000,80000,120000,160000,200000,0,200000,260000])
    ids, dt, last = windows({k: np.asarray(v) for k, v in meta.items()})
    assert last.tolist() == [0,1,0,0,0,0,0,0,1] and dt[-1, 1] == 1.5
    assert ids[-1, 0] == 7


@torch.no_grad()
def test_causal(model, x, dt):
    # Probe the trained head so that a zero readout cannot hide leakage.
    model.eval()
    x = x[:8]
    dt = dt[:8]
    j = torch.full((len(x),), 3, dtype=torch.long)
    pred = model(x, dt, j)
    other = x.clone()
    other[:, 4:] += 10
    dt_other = dt.clone()
    dt_other[:, 4:] = 2.3
    for test in (model(other, dt_other, j), model(x[:, :4], dt[:, :4], j)):
        for key in pred:
            torch.testing.assert_close(test[key], pred[key], atol=2e-5, rtol=1e-6)
    dt_other = dt * 1.6
    timed = model(x, dt_other, j)
    response = max(float((timed[k]-pred[k]).abs().max()) for k in pred)
    if model.arm == "cfc_fixed":
        assert response == 0
    else:
        assert response > 1e-7
    if model.arm == "current":
        other[:, :3] += 10
        torch.testing.assert_close(model(other, dt, j)["center"], pred["center"])


def check(root):
    test_windows()
    data = Data(root)
    baseline = data.baseline()
    seed = 3407
    gen = torch.Generator().manual_seed(seed)
    ids = data.tr[torch.randperm(len(data.tr), generator=gen)[:256]]
    assert data.y["user"][ids].unique().tolist() == TRAIN
    train = data.inputs(ids, "cpu")
    truth = data.target(ids, "cpu")
    results = {}
    for arm in ARMS:
        torch.manual_seed(seed)
        model = Head(arm, data.mean, data.scale)
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        assert validate(model, data, "cpu", lambda: None) == baseline
        model.train()
        with torch.no_grad():
            initial = model(*train)
            torch.testing.assert_close(initial["center"], data.x[ids, 48:50], atol=0, rtol=0)
            torch.testing.assert_close(initial["quality"].softmax(1), data.x[ids, 50:])
            before = float(data.f500.objective(initial, truth, data.qweight))
        start = time.perf_counter()
        for step in range(32):
            s = slice((step % 4)*64, (step % 4 + 1)*64)
            opt.zero_grad(set_to_none=True)
            pred = model(*(v[s] for v in train))
            loss = data.f500.objective(pred, {k: v[s] for k, v in truth.items()}, data.qweight)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
        elapsed = time.perf_counter() - start
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in model.core.parameters())
        test_causal(model, train[0], train[1])
        with torch.no_grad():
            after = float(data.f500.objective(model(*train), truth, data.qweight))
        assert np.isfinite(after) and after < before
        results[arm] = dict(parameters=sum(p.numel() for p in model.parameters()),
                            train_loss_before=before, train_loss_after=after,
                            seconds_32_steps=elapsed)
    continuous = data.tr[data.last[data.tr] > 0]
    gap = data.y["timestamp"][continuous] - data.y["timestamp"][continuous-1]
    return dict(passed=True, device="cpu", torch_version=str(torch.__version__),
                train_users=TRAIN, val_users=VAL, sealed_users=TEST, test_accessed=False,
                train_frames=len(data.tr), val_frames=len(data.va), segments=int((data.last == 0).sum()),
                within_1us_of_40ms=float(((gap-40000).abs() <= 1).double().mean()),
                motion_cut_deg_s=data.high, unchanged_baseline=baseline,
                smoke_seed=seed, unique_train_endpoints=len(ids), steps=32, batch=64,
                initial_heads_replay_full_val=True, fitted_heads_evaluated_on_val=False, checks=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(check(args.source.resolve()), indent=2, allow_nan=False))

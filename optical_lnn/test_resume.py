"""Small isolated scheduler/optimizer regression test on synthetic data only."""
import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch

import fit_optical as run
from optical_data import TRAIN


def test_training():
    torch.set_num_threads(2)
    torch.manual_seed(123)
    user = torch.tensor(TRAIN * 4)
    x = torch.randn(len(user), 8, 53)
    x[:, :, -3:] = x[:, :, -3:].softmax(-1)
    dt = torch.ones(len(x), 8)
    dt[:, 0] = 0
    last = torch.full((len(x),), 7)
    data = SimpleNamespace(
        tr=torch.arange(len(user)), va=[], y={"user": user}, counts=torch.bincount(user),
        high=0., mean=torch.zeros(53), scale=torch.ones(53), qweight=torch.ones(3),
        inputs=lambda i, _: (x[i], dt[i], last[i]), target=lambda i, _: None,
        f500=SimpleNamespace(objective=lambda o, *_: o["center"].square().mean()))
    # Flat scores trigger five rollbacks with five more epochs after the last.
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
            patch.object(run, "validate", return_value={"all_deg": 1.}):
        one, two = (Path(tmp)/name for name in ("all", "resumed"))
        def train(folder, poll=lambda: None):
            run.fit(data, folder, "cfc", 3407, "cpu", poll)
        train(one)
        def pause():
            history = two/"history.json"
            if history.exists() and len(run.json.loads(history.read_text())) == 8:
                raise KeyboardInterrupt
        try:
            train(two, pause)
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("Pause not reached")
        train(two)
        a, b = (torch.load(folder/"last.pt", weights_only=True) for folder in (one, two))
        assert a["action"] == b["action"] == "converged"
        assert len(b["history"]) == 31 and b["halves"] == 5
        assert [r["epoch"] for r in b["history"] if r["action"] == "rollback"] == [6,11,16,21,26]
        assert [r["loss"] for r in a["history"]] == [r["loss"] for r in b["history"]]
        for key in ("model", "order_rng", "rng"):
            torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
        torch.testing.assert_close(a["optimizer"]["state"], b["optimizer"]["state"], atol=0, rtol=0)
        assert all(int(s["step"]) == 2 for s in b["best"]["optimizer"]["state"].values())
        assert all(int(s["step"]) == 12 for s in b["optimizer"]["state"].values())
    assert run.action(10., {}) == run.action(float("nan"), {}) == "design_stop"


if __name__ == "__main__":
    test_training()
    print("Passed synthetic pause, exact CPU resume, Adam rollback, and design-stop tests.")

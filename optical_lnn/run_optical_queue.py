"""Isolated optical run, serial by seed and round-robin by completed epoch."""
import argparse
import datetime as dt
import json
import msvcrt
import os
import time

import torch
from fit_optical import HERE, SOURCE, ARMS, Data, digest, fit, save

ROOT = SOURCE.resolve()
DEST = HERE / "runs"
SEEDS = (3407, 3408, 3409)
# Retain the November pause on the old event queue. The explicit new start
# applies only to this optical run, and only to this unchanged historical file.
OLD_STOP = ROOT / "STOP"
OLD_ID = (1407374898202102, 1794751120868362500, 81)
OLD_HASH = "d8dfbbfac681f2f8b22e3f6a4bade453d43040085a55117cc4b610d8f61e9ec7"


def check_pause():
    for folder in (ROOT, ROOT.parent, DEST, HERE, HERE.parent):
        for name in ("STOP", "STOP.txt", "STOP_TRAINING", "STOP_TRAINING.txt"):
            p = folder / name
            if not p.exists():
                continue
            if p == OLD_STOP:
                st = p.stat()
                if (st.st_ino, st.st_mtime_ns, st.st_size) == OLD_ID and digest(p) == OLD_HASH:
                    continue
            raise SystemExit(f"Paused by {p}")


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def run():
    torch.set_num_threads(2)
    info = dict(pid=os.getpid(), started=utc(), device="cpu", threads=2, seeds=SEEDS,
                arms=ARMS, test_opened=False, run_script_sha256=digest(__file__),
                optical_only=True, status="loading", models={})
    def publish(**values):
        info.update(updated=utc(), **values)
        save(DEST / "status.json", info)
    last_check = 0.
    def poll():
        nonlocal last_check
        t = time.monotonic()
        if t - last_check >= 1:
            check_pause()
            last_check = t
    def summary(folder):
        f = folder / "history.json"
        if not f.exists():
            return dict(epochs=0, completed=False)
        rows = json.loads(f.read_text(encoding="utf-8"))
        best = next((r for r in reversed(rows) if r["action"] == "improved"), None)
        result = dict(epochs=rows[-1]["epoch"], completed=(folder/"complete.json").is_file(),
                      last_deg=rows[-1]["val"]["all_deg"], halves=rows[-1]["halves"])
        if best:
            result.update(best_epoch=best["epoch"], best_deg=best["val"]["all_deg"],
                          high_deg=best["val"]["high_deg"], coverage=best["val"]["coverage"])
        return result
    publish()
    try:
        check_pause()
        data = Data(ROOT)
        baseline = data.baseline()
        save(DEST/"baseline.json", baseline)
        for seed in SEEDS:
            for arm in ARMS:
                key = f"{arm}_{seed}"
                info["models"][key] = summary(DEST/key)
        for seed in SEEDS:
            while True:
                pending = [a for a in ARMS if not info["models"][f"{a}_{seed}"]["completed"]]
                if not pending:
                    break
                arm = min(pending, key=lambda a: info["models"][f"{a}_{seed}"]["epochs"])
                key = f"{arm}_{seed}"
                check_pause()
                publish(status="training", active=key, epoch=info["models"][key]["epochs"]+1)
                fit(data, DEST/key, arm, seed, "cpu", poll, one_epoch=True)
                info["models"][key] = summary(DEST/key)
        publish(status="completed", active=None, epoch=None)
    except BaseException as e:
        publish(status="stopped" if isinstance(e, (KeyboardInterrupt, SystemExit)) else "failed",
                reason=repr(e))
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start-optical-only", action="store_true", required=True)
    p.parse_args()
    check_pause()
    DEST.mkdir(exist_ok=True)
    with (DEST/"fit.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        run()

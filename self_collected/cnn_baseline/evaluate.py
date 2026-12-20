"""Calibrate on validation labels, then score test predictions or a checkpoint."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from events_io import read_events, read_labels, split_ids
from model import load_model
from predict import predict


def screen(folder, times):
    timing = json.loads((folder / "speck_timing.json").read_text(encoding="utf-8"))
    origin = timing["stopwatch_start_host_estimate_ns"]
    with (folder / "presentation.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    ticks = np.array([(int(r["submit_after_ns"]) - origin) / 1000 for r in rows])
    if not len(ticks) or not (np.diff(ticks) > 0).all():
        raise ValueError(f"Expected increasing presentation times: {folder}")
    return np.stack([np.interp(times, ticks, [float(r[k]) for r in rows],
                              left=np.nan, right=np.nan)
                     for k in ("yaw_deg", "pitch_deg")], axis=1)


def design(xy):
    return np.column_stack((xy, np.ones(len(xy))))


def rays(angles):
    yaw, pitch = np.radians(angles).T
    return np.stack([np.sin(yaw) * np.cos(pitch), np.sin(pitch),
                     np.cos(yaw) * np.cos(pitch)], axis=1)


def angle(a, b):
    dots = (rays(a) * rays(b)).sum(axis=1)
    return np.degrees(np.arccos(np.clip(dots, -1, 1)))


def from_weights(root, weights, device, batch_size):
    model = load_model(weights, device)
    rows = []
    for i in split_ids()[2]:
        folder = root / f"record_{i:03}"
        labels = read_labels(folder)
        x = read_events(folder / "events.csv")
        xy = predict(x, labels[:, 0], model, device, batch_size)
        error = np.linalg.norm(xy - labels[:, 1:], axis=1)
        rows.append(np.column_stack((np.full(len(labels), i), labels, xy, error)))
    return np.concatenate(rows)


def score(root, d):
    _, validation, test = split_ids()
    calibration, target, labels = [], [], []
    if d.ndim != 2 or d.shape[1] != 7:
        raise ValueError("Expected the seven-column test CSV produced by train.py")
    if set(d[:, 0]) != set(test):
        raise ValueError("Expected the complete test split from train.py")
    for i in validation + test:
        folder = root / f"record_{i:03}"
        a = read_labels(folder)
        g = screen(folder, a[:, 0])
        if i in validation:
            calibration.append(np.column_stack((a[:, 1:], g)))
        else:
            target.append(g)
            labels.append(np.column_stack((np.full(len(a), i), a)))
    c = np.concatenate(calibration)
    c = c[np.isfinite(c).all(axis=1)]
    w, _, rank, _ = np.linalg.lstsq(design(c[:, :2]), c[:, 2:], rcond=None)
    if rank != 3:
        raise ValueError("Incomplete calibration geometry")
    gt = np.concatenate(labels)
    if (gt.shape != d[:, :4].shape or not np.allclose(gt, d[:, :4], atol=1e-4, rtol=0)
            or not np.isfinite(d[:, 4:6]).all()):
        raise ValueError("Prediction order, timestamps or coordinates do not match test labels")
    p = design(d[:, 4:6]) @ w
    mapped = angle(p, design(gt[:, 2:4]) @ w)
    target_error = angle(p, np.concatenate(target))
    if not np.isfinite(target_error).any():
        raise ValueError("No test timestamps overlap the presentation data")
    return dict(n=len(d), mean_px=float(np.linalg.norm(gt[:, 2:4] - d[:, 4:6], axis=1).mean()),
                mapped_deg=float(mapped.mean()), n_target=int(np.isfinite(target_error).sum()),
                target_deg=float(np.nanmean(target_error)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--predictions", type=Path)
    inputs.add_argument("--weights", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.weights:
        d = from_weights(args.data, args.weights, args.device, args.batch_size)
    else:
        d = np.loadtxt(args.predictions, delimiter=",", skiprows=1, ndmin=2)
    print(json.dumps(score(args.data, d), indent=2))

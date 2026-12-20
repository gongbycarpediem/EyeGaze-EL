"""Predict pupil centers using a single events.csv file, without annotations."""
import argparse
from pathlib import Path

import numpy as np
import torch

from events_io import read_events, surfaces
from model import forward_batch, load_model


@torch.inference_mode()
def predict(events, times, model, device, batch_size=128):
    chunks = (forward_batch(model, x).cpu() for x in surfaces(events, times, device, batch_size))
    return torch.cat(list(chunks)).numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--step-us", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.step_us <= 0:
        parser.error("--step-us must be positive")
    torch.set_num_threads(4)
    model = load_model(args.weights, args.device)
    events = read_events(args.events)
    t = np.arange(events[:, 0].min(), events[:, 0].max() + 1, args.step_us, dtype=np.int64)
    xy = predict(events, t, model, args.device, args.batch_size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        np.savetxt(stream, np.column_stack((t, xy)), delimiter=",",
                   header="device_time_us,pupil_x_px,pupil_y_px",
                   fmt=["%d", "%.8f", "%.8f"], comments="")

"""Matched optical residual heads. No labels, calibration or identities enter forward."""
import math

import numpy as np
import torch
from torch import nn

ARMS = ("current", "transformer", "cfc", "cfc_fixed")
MAX_LEN = 8


def windows(meta):
    """Right-pad at the endpoint. A gap in the original index also breaks CAL/guard runs."""
    i = np.arange(len(meta["user"]))
    contiguous = np.diff(meta["index"]) == 1
    for key in ("user", "eye", "split"):
        contiguous &= np.diff(meta[key]) == 0
    gap = np.diff(meta["timestamp"])
    contiguous &= (gap > 0) & (gap <= 100_000)
    segment = np.maximum.accumulate(np.where(np.r_[True, ~contiguous], i, 0))
    first = np.maximum(segment, i - MAX_LEN + 1)
    ids = np.minimum(first[:, None] + np.arange(MAX_LEN), i[:, None])
    dt = np.zeros(ids.shape, dtype=np.float32)
    dt[:, 1:] = np.diff(meta["timestamp"][ids], axis=1) / 40_000.
    assert (ids <= i[:, None]).all() and (segment[ids] == segment[:, None]).all()
    assert np.array_equal(ids[i, i - first], i)
    return tuple(torch.from_numpy(x) for x in (ids, dt, i - first))


class CfC(nn.Module):
    """Dense gated closed-form continuous-time recurrence; dt is in 40 ms units."""
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(64, 44), nn.Tanh(), nn.Linear(44, 128))

    def forward(self, x, dt):
        state = torch.zeros_like(x[:, 0])
        states = []
        for t in range(x.size(1)):
            u, v, slope, bias = self.backbone(torch.cat((x[:, t], state), -1)).chunk(4, -1)
            gate = torch.sigmoid(bias + slope * dt[:, t, None])
            state = torch.lerp(u.tanh(), v.tanh(), gate)
            states.append(state)
        return torch.stack(states, 1)


class Head(nn.Module):
    def __init__(self, arm, mean, scale):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.project = nn.Linear(54, 32)
        self.norm = nn.LayerNorm(32)
        self.readout = nn.Linear(32, 5)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        if arm == "transformer":
            self.core = nn.TransformerEncoderLayer(
                32, 4, 64, dropout=0., activation="gelu", batch_first=True, norm_first=True)
        else:
            self.core = CfC()
        phase = torch.arange(MAX_LEN)[:, None] * torch.exp(
            -math.log(10000.) * torch.arange(0, 32, 2) / 32)
        self.register_buffer("pos", torch.stack((phase.sin(), phase.cos()), -1).flatten(1))
        self.register_buffer("future", torch.ones(MAX_LEN, MAX_LEN, dtype=torch.bool).triu(1))

    def encode(self, x, dt):
        if self.arm == "cfc_fixed":
            dt = (dt > 0).to(x.dtype)
        z = ((x - self.mean) / self.scale).clamp(-10., 10.)
        h = self.project(torch.cat((z, dt.unsqueeze(-1)), -1)) + self.pos[:x.size(1)]
        if self.arm == "transformer":
            return self.core(h, src_mask=self.future[:x.size(1), :x.size(1)])
        return self.core(h, dt)

    def forward(self, x, dt, last):
        row = torch.arange(x.size(0), device=x.device)
        base = x[row, last]
        if self.arm == "current":
            # Same clock, unroll length and active parameters, but no historical image.
            x = base[:, None].expand_as(x)
        # Right padding lies strictly after 'last', invisible to both causal cores.
        h = self.encode(x, dt)[row, last]
        residual = self.readout(self.norm(h))
        return {"center": base[:, 48:50] + 16. * residual[:, :2].tanh(),
                "quality": base[:, 50:53].clamp_min(1e-12).log() + residual[:, 2:]}

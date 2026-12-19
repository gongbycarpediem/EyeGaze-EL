"""Causal optical CfC refiners. Quality is frozen, only centers are learned."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from optical_data import digest

IMAGE_SHA = "e164e112d1814fabc4433809df98b1b5abdfdd138b20a17ee1ffe5282c07439a"


@dataclass(frozen=True)
class Spec:
    length: int = 4
    width: int = 64
    local: bool = True
    memory: bool = False
    repeat: bool = False
    fixed: bool = False


@torch.no_grad()
def crop_features(images, center):
    # Coordinates use the same pixel centers as VisionSSM. Only predicted
    # optical centers enter the crop. No training/validation geometry here.
    axis = torch.arange(16, device=center.device, dtype=center.dtype) - 7.5
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    xy = torch.stack([xx / 96., yy / 64.], -1)
    origin = (center + .5) / center.new_tensor([346., 260.])
    grid = 2 * (origin[:, None, None, :] + xy) - 1
    local = F.grid_sample(images.float() / 255., grid, align_corners=False,
                          mode="bilinear", padding_mode="border").flatten(1)
    std, mean = torch.std_mean(local, dim=1, unbiased=False, keepdim=True)
    return ((local - mean) / std.clamp_min(.03)).clamp(-5, 5)


class GPUData:
    def __init__(self, d, root, poll):
        self.d = d
        self.base = d.x.cuda()
        self.center = self.base[:, 48:50].contiguous()
        self.x = ((self.base - d.mean.cuda())/d.scale.cuda()).clamp(-10, 10)
        self.train = d.tr.cuda()
        # Loss tensors indexed by TRAIN rank, never by any VAL endpoint.
        self.labels = d.target(d.tr, "cuda")
        self.valid = self.labels["reference"].isfinite().all(1)
        for key in ("geometry", "reference"):
            self.labels[key] = self.labels[key].nan_to_num()
        self.scale = self.x.new_tensor([346.,260.])
        self.windows = {}
        f = root/"data/images96.npy"
        if digest(f) != IMAGE_SHA:
            raise ValueError("Optical image cache changed")
        a = np.load(f, mmap_mode="r")
        if a.shape != (len(d.x), 1, 64, 96) or a.dtype != np.uint8:
            raise ValueError("Unexpected optical image data")
        self.patch = torch.empty((len(d.x),256), device="cuda", dtype=torch.float16)
        for i in range(0, len(d.x), 2048):
            poll()
            s = slice(i, i+2048)
            img = torch.from_numpy(np.array(a[s])).cuda()
            self.patch[s] = crop_features(img, self.center[s])

    def window(self, length):
        if length not in self.windows:
            i = torch.arange(len(self.x))
            # d.last == 0 is exactly the start of a segment, including
            # changes of role, eye, user, clock or original frame index.
            start = torch.where(self.d.last == 0, i, 0).cummax(0).values
            real = i[:,None] + torch.arange(1-length, 1)
            keys = torch.maximum(start[:,None], real)
            active = real >= start[:,None]
            assert (keys <= i[:,None]).all() and (start[keys] == start[:,None]).all()
            clock = self.d.y["timestamp"][keys]
            gap = torch.diff(clock, prepend=clock[:, :1], dim=1).float() / 40000.
            self.windows[length] = keys.cuda(), gap.cuda(), active.cuda()
        return self.windows[length]

    def inputs(self, ids, spec):
        keys, dt, mask = (a[ids] for a in self.windows[spec.length])
        if spec.repeat:
            keys = ids[:,None].expand_as(keys)
        return (self.x[keys], self.center[keys], dt, mask,
                self.patch[keys].float() if spec.local else None)

    def loss(self, center, train_rank, keep):
        b = {k: v[train_rank] for k,v in self.labels.items() if k != "quality"}
        known = self.valid[train_rank] & keep
        ray = self.d.f500.mixed_ray(center, b)
        chord = ((ray-b["reference"]).square().sum(-1)+1e-6).sqrt()
        xy = F.smooth_l1_loss(center/self.scale, b["geometry"][:,:2]/self.scale,
                               reduction="none").mean(1)
        return ((8*chord+2*xy)*known).sum()/known.sum().clamp_min(1)


class Liquid(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        h = spec.width
        # The two deltas are derived from prior *predictions* in this window.
        self.patch = nn.Sequential(nn.Linear(256,32), nn.SiLU()) if spec.local else None
        self.project = nn.Linear(56 + (32 if spec.local else 0), h)
        self.cell = nn.Sequential(nn.Linear(2*h,h), nn.Tanh(), nn.Linear(h,4*h))
        if spec.memory:
            self.log_tau = nn.Parameter(torch.linspace(-2, 2, h))
        self.readout = nn.Sequential(nn.Linear(h,h), nn.SiLU(), nn.Linear(h,2))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, x, xy, dt, active, patch):
        dt = dt.unsqueeze(-1)
        if self.spec.fixed:
            dt = (dt > 0).float()
        delta = torch.diff(xy, dim=1, prepend=xy[:,:1])
        motion = torch.where(dt > 0, (delta/4).asinh(), 0.)
        parts = [x, motion, dt]
        if self.patch is not None:
            parts.append(self.patch(patch))
        z = self.project(torch.cat(parts, -1))
        h = torch.zeros_like(z[:,0])
        if self.spec.memory:
            retain = torch.where(dt>0, (-dt/self.log_tau.clamp(-4,4).exp()).exp(), 0.)
        for t in range(z.size(1)):
            u,v,a,b = self.cell(torch.cat((z[:,t],h),-1)).chunk(4,-1)
            update = torch.lerp(u.tanh(),v.tanh(),torch.sigmoid(a*dt[:,t]+b))
            if self.spec.memory:
                update = torch.lerp(update,h,retain[:,t])
            h = torch.where(active[:,t,None], update, h)
        return xy[:,-1] + 8*self.readout(h).tanh()

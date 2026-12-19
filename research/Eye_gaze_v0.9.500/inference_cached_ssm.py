"""Frozen image SSM inference: precomputed spatial kernels and fixed-batch replay.

This caches model constants and GPU work submission, not outputs from past eyes.
It does not change the trained network or skip any input images.
"""
import copy
import torch
from torch import nn
from torch.nn import functional as F


class FrozenAxialSSM(nn.Module):
    def __init__(self, block, spatial_shape=(32,48)):
        super().__init__()
        self.norm = block.norm
        self.mix = block.mix
        self.ff = block.ff
        self.selective = block.selective
        if self.selective:
            self.input_gate = block.input_gate
            self.output_gate = block.output_gate
        for axis, n in enumerate(spatial_shape):
            rate = block.log_rate[axis].detach().float()
            a = torch.exp(-F.softplus(rate))
            i = torch.arange(n, device=rate.device)
            delta = i[:, None] - i[None, :]
            f = (1-a[:, None, None]) * a[:, None, None] ** delta.clamp_min(0)[None]
            f = f * (delta >= 0)[None] / (1-a[:, None, None] ** (i+1)[None, :, None]).clamp_min(1e-5)
            self.register_buffer('kernel_' + str(axis), (f + f.flip((-1, -2))) * .5)

    def scan(self, x, axis, kernel):
        v = x.movedim(axis, -2).float()
        return torch.einsum('...jc,cij->...ic', v, kernel).movedim(-2, axis)

    def forward(self, x):
        z = self.norm(x)
        u = z * (2 * torch.sigmoid(self.input_gate(z))) if self.selective else z
        y = (self.scan(u, 1, self.kernel_0) + self.scan(u, 2, self.kernel_1)) * .5
        if self.selective:
            y = y * (2 * torch.sigmoid(self.output_gate(z)))
        x = x + self.mix(y)
        return x + self.ff(x)


@torch.inference_mode()
def freeze_spatial_kernels(model,spatial_shape=None):
    frozen = copy.deepcopy(model).eval().requires_grad_(False)
    if spatial_shape is None:spatial_shape=tuple(frozen.pos.shape[1:3])
    frozen.blocks = nn.ModuleList([FrozenAxialSSM(b,spatial_shape) for b in frozen.blocks])
    return frozen


class FixedBatchReplay:
    """Output buffers remain valid until the next call. Input must match example.

    Rebuild this object after loading new weights or changing shape/device/dtype.
    Input is already on the GPU; preprocessing, transfers and CAL are outside.
    """
    @torch.inference_mode()
    def __init__(self, model, example):
        self.model = model.eval().requires_grad_(False)
        self.input = example.detach().clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(8):
                self.model(self.input)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = self.model(self.input)

    @torch.inference_mode()
    def __call__(self, x):
        if x.shape != self.input.shape or x.dtype != self.input.dtype or x.device != self.input.device:
            raise ValueError('Replay input must match captured shape, dtype and device')
        self.input.copy_(x)
        self.graph.replay()
        return self.output

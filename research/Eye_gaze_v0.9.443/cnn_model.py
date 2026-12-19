"""Pure F443 shared CNN and log-SPD geometry, with no old harness imports.

Source conventions: F374/localizer.py, F413/phase_conv.py,
F413/shape_source.py (shape_log/fit/decode), F413/prior_source.py
(inverse_shape). Hard forward retains 64 eccentric-anomaly normal samples.
Spectral backward uses continuous repeated-eigenvalue limits, avoiding the
undefined individual eigenvector gradients of a circular ellipse.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class PhaseDepthwise(nn.Module):
    def __init__(self, source):
        super().__init__()
        assert source.kernel_size == (5, 5) and source.dilation == (3, 3) and source.padding == (6, 6)
        assert source.stride == (1, 1) and source.in_channels == source.out_channels == source.groups
        self.weight, self.bias, self.groups = source.weight, source.bias, source.groups

    def forward(self, x):
        n, c, h, w = x.shape
        ph, pw = (-h) % 3, (-w) % 3
        x = F.pad(x, (0, pw, 0, ph))
        hh, ww = (h + ph) // 3, (w + pw) // 3
        z = x.reshape(n, c, hh, 3, ww, 3).permute(0, 3, 5, 1, 2, 4).reshape(n * 9, c, hh, ww)
        y = F.conv2d(z, self.weight, self.bias, padding=2, groups=self.groups)
        return y.reshape(n, 3, 3, c, hh, ww).permute(0, 3, 4, 1, 5, 2).reshape(n, c, h + ph, w + pw)[:, :, :h, :w].contiguous()


def normalize_image(x):
    """Input is float32 raw uint8 / 255, as in F374/F413."""
    return ((x - x.mean((2, 3), keepdim=True)) /
            x.std((2, 3), unbiased=False, keepdim=True).clamp_min(1 / 255)).clamp(-5, 5)


def centers(logits):
    prob = logits.softmax(1).reshape(-1, 64, 96)
    x = (torch.arange(96, dtype=logits.dtype, device=logits.device) + .5) * 346 / 96 - .5
    y = (torch.arange(64, dtype=logits.dtype, device=logits.device) + .5) * 260 / 64 - .5
    return torch.stack([(prob.sum(1) * x).sum(1), (prob.sum(2) * y).sum(1)], 1)


def heatmap(center):
    center = center * center.new_tensor([96 / 346, 64 / 260]) + center.new_tensor([.5 * 96 / 346 - .5, .5 * 64 / 260 - .5])
    y, x = torch.meshgrid(torch.arange(64, dtype=center.dtype, device=center.device),
                          torch.arange(96, dtype=center.dtype, device=center.device), indexing="ij")
    logits = -.5 * ((x[None] - center[:, 0, None, None]) ** 2 + (y[None] - center[:, 1, None, None]) ** 2) / 1.5 ** 2
    return logits.flatten(1).softmax(1)


class SharedCNN(nn.Module):
    def __init__(self, seed, phase=True):
        super().__init__()
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Conv2d(1, 8, 5, padding=2), nn.SiLU(),
            nn.Conv2d(8, 8, 5, padding=4, dilation=2, groups=8), nn.SiLU(),
            nn.Conv2d(8, 16, 1), nn.SiLU(),
            nn.Conv2d(16, 16, 5, padding=6, dilation=3, groups=16), nn.SiLU(), nn.Conv2d(16, 1, 1))
        if phase:
            self.net[6] = PhaseDepthwise(self.net[6])
        self.phase = bool(phase)
        assert sum(p.numel() for p in self.parameters()) == 993

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (1, 64, 96) or not x.is_floating_point():
            raise ValueError("Expected normalized-to-0..1 floating images [B,1,64,96]")
        z = self.net[:-1](normalize_image(x))
        logits = self.net[-1](z).flatten(1)
        features = (z.flatten(2) * logits.softmax(1)[:, None, :]).sum(2)
        return {"logits": logits, "center": centers(logits), "features": features}


def sym(v):
    return torch.stack((v[:, 0], v[:, 1] / 2 ** .5, v[:, 1] / 2 ** .5, v[:, 2]), 1).reshape(-1, 2, 2)


def shape_log(geometry):
    a, b, t = geometry[:, 2], geometry[:, 3], geometry[:, 4]
    c, s = torch.cos(t), torch.sin(t)
    la, lb = 2 * a.log(), 2 * b.log()
    return torch.stack((la * c * c + lb * s * s, 2 ** .5 * (la - lb) * c * s, la * s * s + lb * c * c), 1)


@torch.no_grad()
def fit_shape(features, geometry):
    """F413 standardized ridge .1; callers supply valid training-prefix rows only."""
    x, g = features.detach().double(), geometry.detach().double()
    if x.ndim != 2 or x.shape[1] != 16 or g.shape != (len(x), 5) or len(x) < 2:
        raise ValueError("Shape fit needs aligned [N,16] features and [N,5] geometry")
    if not torch.isfinite(x).all() or not torch.isfinite(g).all() or not (g[:, 2:4] > 0).all():
        raise ValueError("Invalid training shape data")
    y = shape_log(g)
    xm, xs = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-6)
    ym, ys = y.mean(0), y.std(0, unbiased=False).clamp_min(1e-6)
    a, b = (x - xm) / xs, (y - ym) / ys
    n, k = x.shape
    reg = .1 * torch.eye(k, dtype=x.dtype, device=x.device)
    weight = torch.linalg.solve(a.T @ a / n + reg, a.T @ b / n)
    augmented = torch.cat((a / n ** .5, reg.sqrt()))
    target = torch.cat((b / n ** .5, torch.zeros((k, 3), dtype=x.dtype, device=x.device)))
    qr = torch.linalg.lstsq(augmented, target, driver="gels").solution
    torch.testing.assert_close(qr, weight, rtol=1e-9, atol=1e-9)
    compiled = weight * ys[None, :] / xs[:, None]
    eigenvalues = torch.linalg.eigvalsh(sym(y))
    return {"weight": compiled.detach(), "bias": (ym - xm @ compiled).detach(), "constant": ym.detach(),
            "limits": (float(eigenvalues.min()), float(eigenvalues.max())), "fit_images": n,
            "qr_maxdiff": float((qr - weight).abs().max()), "training_only_required": True}


class _DecodeSPD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, matrix, lo, hi):
        values, Q = torch.linalg.eigh(matrix)
        clipped = values.clamp(lo, hi)
        eig = clipped.exp()
        ctx.save_for_backward(values, Q, eig)
        ctx.lo, ctx.hi = lo, hi
        return Q @ torch.diag_embed(eig) @ Q.transpose(-1, -2)

    @staticmethod
    def backward(ctx, grad):
        values, Q, eig = ctx.saved_tensors
        symmetric_grad = (grad + grad.transpose(-1, -2)) * .5
        local = Q.transpose(-1, -2) @ symmetric_grad @ Q
        derivative = eig * ((values >= ctx.lo) & (values <= ctx.hi))
        gap = values[:, 0] - values[:, 1]
        repeated = gap.abs() <= 1e-12 * values.abs().amax(1).clamp_min(1)
        slope = (eig[:, 0] - eig[:, 1]) / torch.where(repeated, torch.ones_like(gap), gap)
        slope = torch.where(repeated, derivative.mean(1), slope)
        coeff = torch.stack((derivative[:, 0], slope, slope, derivative[:, 1]), 1).reshape(-1, 2, 2)
        return Q @ (local * coeff) @ Q.transpose(-1, -2), None, None


class _NormalGram64(torch.autograd.Function):
    @staticmethod
    def forward(ctx, C):
        matrices, values, bases = [], [], []
        theta = torch.arange(64, dtype=C.dtype, device=C.device) * 2 * math.pi / 64
        directions = torch.stack((theta.cos(), theta.sin()), 1)
        # Preserve reference per-ellipse operation order, including normalized
        # normals rather than an analytic continuous integral in hard forward.
        for matrix in C:
            val, Q = torch.linalg.eigh(matrix)
            points = directions @ torch.diag(val.sqrt()) @ Q.T
            normals = points @ torch.linalg.inv(matrix)
            normals = normals / normals.norm(dim=1, keepdim=True)
            matrices.append(normals.T @ normals / 64)
            values.append(val); bases.append(Q)
        ctx.save_for_backward(torch.stack(values), torch.stack(bases), directions)
        return torch.stack(matrices)

    @staticmethod
    def backward(ctx, grad):
        values, Q, directions = ctx.saved_tensors
        local = Q.transpose(-1, -2) @ ((grad + grad.transpose(-1, -2)) * .5) @ Q
        u = directions[:, 0].square()[None, :] / values[:, :1]
        v = directions[:, 1].square()[None, :] / values[:, 1:]
        common = (u * v / (u + v).square()).mean(1)
        h1, h2 = (u / (u + v)).mean(1), (v / (u + v)).mean(1)
        gap = values[:, 0] - values[:, 1]
        repeated = gap.abs() <= 1e-10 * values.abs().amax(1).clamp_min(1)
        slope = (h1 - h2) / torch.where(repeated, torch.ones_like(gap), gap)
        slope = torch.where(repeated, -.25 / values.mean(1), slope)
        diagonal_difference = local[:, 1, 1] - local[:, 0, 0]
        gradient = torch.stack((diagonal_difference * common / values[:, 0], local[:, 0, 1] * slope,
                                local[:, 1, 0] * slope, -diagonal_difference * common / values[:, 1]), 1).reshape(-1, 2, 2)
        return Q @ gradient @ Q.transpose(-1, -2)


def decode_shape(log_shape, limits):
    """Hard reference log-SPD clipping; finite spectral derivative at circles."""
    matrix = sym(log_shape)
    lo, hi = map(float, limits)
    if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
        raise ValueError("Invalid training-derived log-eigenvalue limits")
    C = _DecodeSPD.apply(matrix, lo, hi)
    with torch.no_grad():
        eig = torch.linalg.eigvalsh(matrix)
        hit = ((eig < lo) | (eig > hi)).any(1)
    return C, hit


def inverse_shape(C):
    """Differentiable inverseC/inverseH with the original64-normal hard H."""
    if C.ndim == 2:
        ci, hi = inverse_shape(C[None])
        return ci[0], hi[0]
    invC = torch.linalg.inv(C)
    H = _NormalGram64.apply(C)
    trace = H.diagonal(dim1=-2, dim2=-1).sum(-1)
    H = H + 1e-3 * trace[:, None, None] / 2 * torch.eye(2, dtype=C.dtype, device=C.device)
    return invC, torch.linalg.inv(H)


def shape_geometry(features, head):
    x = features.double()
    weight = head["weight"].detach().to(device=x.device, dtype=x.dtype)
    bias = head["bias"].detach().to(device=x.device, dtype=x.dtype)
    C, hit = decode_shape(x @ weight + bias, head["limits"])
    invC, invH = inverse_shape(C)
    stats = {"batch_size": len(x), "clamp_count": int(hit.sum()), "clamp_fraction": float(hit.double().mean())}
    return invC, invH, stats


def budget():
    return {"parameters": 993, "CNN_MAC_per_image_phase": 5876736, "CNN_MAC_per_image_dilated": 5799936,
            "shape_MAC_per_image": 98352, "shape_parameters": 51,
            "exclusions": "Normalization, SiLU, softmax, spectral decoding, 64 normals, inversion, memory/quality teacher; no energy claim."}


def self_test():
    """CPU only, no training or external data. Called explicitly by the driver."""
    torch.set_num_threads(1)
    a, b = SharedCNN(1337, False), SharedCNN(1337, True)
    for key, value in a.state_dict().items():
        torch.testing.assert_close(value, b.state_dict()[key], atol=0, rtol=0)
    x = torch.rand(2, 1, 64, 96)
    aa, bb = a(x), b(x)
    for key in aa:
        torch.testing.assert_close(aa[key], bb[key], atol=2e-5, rtol=2e-5)
    bb["center"].square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in b.parameters())
    cases = [torch.tensor([[5.9, .4, 5.3]], dtype=torch.float64),
             torch.tensor([[5.5, 0., 5.5]], dtype=torch.float64),
             torch.tensor([[5.5, 1e-11, 5.5 + 1e-11]], dtype=torch.float64)]
    for v in cases:
        v.requires_grad_()
        def evaluate(z):
            C, _ = decode_shape(z, (3., 8.))
            ci, hi = inverse_shape(C)
            return torch.cat((ci.flatten(), hi.flatten()))
        assert torch.autograd.gradcheck(evaluate, (v,), eps=1e-5, atol=3e-6, rtol=2e-4)
        C, _ = decode_shape(v, (3., 8.))
        ci, hi = inverse_shape(C)
        val, Q = torch.linalg.eigh(C[0].detach())
        theta = torch.arange(64, dtype=torch.float64) * 2 * math.pi / 64
        points = torch.stack((theta.cos(), theta.sin()), 1) @ torch.diag(val.sqrt()) @ Q.T
        normals = points @ torch.linalg.inv(C[0].detach())
        normals /= normals.norm(dim=1, keepdim=True)
        H = normals.T @ normals / 64
        H += 1e-3 * H.trace() / 2 * torch.eye(2, dtype=torch.float64)
        torch.testing.assert_close(ci[0], torch.linalg.inv(C[0]), atol=0, rtol=0)
        torch.testing.assert_close(hi[0], torch.linalg.inv(H), atol=0, rtol=0)
    return {"parameters": 993, "same_seed_state_exact": True, "phase_forward_close": True,
            "CNN_gradients_finite": True, "geometry_gradcheck_noncircular_circular_nearcircular": True,
            "hard_64_normal_inverse_exact": True, "CPU_only": True}


if __name__ == "__main__":
    import json
    print(json.dumps(self_test()))

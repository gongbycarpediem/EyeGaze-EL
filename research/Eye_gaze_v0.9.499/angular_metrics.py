"""Resolution-independent angular evaluation. Calibration inputs must be TRAIN/CAL only."""
import numpy as np

def unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, n, out=np.full_like(v, np.nan), where=np.isfinite(n) & (n > 0))

def error_deg(pred, target):
    a, b = unit(pred), unit(target)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1),
                                np.sum(a*b, axis=-1)))

def to_native(center, input_wh, crop_xywh=(0, 0, 346, 260)):
    """Pixel-center coordinates; inverse resize AND crop, including 1x1 inputs."""
    xy = np.asarray(center, dtype=np.float64)
    l, t, w, h = crop_xywh
    return (xy + .5) * np.array([w, h]) / np.array(input_wh) - .5 + [l, t]

def nominal_screen_ray(col_row, screen_wh=(1920, 1080), diagonal_mm=1016.,
                       distance_mm=400., eye_offset_mm=(0.,0.,0.)):
    """Nominal centered-screen geometry, not measured eye/head pose."""
    wh = np.asarray(screen_wh, dtype=float)
    xy_mm = (np.asarray(col_row, dtype=float) - wh/2) * diagonal_mm/np.linalg.norm(wh)
    xyz = np.concatenate([xy_mm, np.full((*xy_mm.shape[:-1],1), distance_mm)], axis=-1)
    return unit(xyz - np.asarray(eye_offset_mm))

def design(center, mean, scale):
    x, y = ((np.asarray(center)-mean)/scale).T
    return np.stack([x*x, x*y, y*y, x, y, np.ones_like(x)], -1)

def fit_calibration(train_native_centers, train_target_rays):
    c, r = np.asarray(train_native_centers), unit(train_target_rays)
    ok = np.isfinite(c).all(-1) & np.isfinite(r).all(-1) & (r[:,2] > 0)
    c, r = c[ok], r[ok]
    mean, scale = c.mean(0), np.maximum(c.std(0), 1e-3)
    X = design(c, mean, scale)
    weight, _, rank, _ = np.linalg.lstsq(X, r[:,:2]/r[:,2:], rcond=None)
    if rank < 6: raise ValueError("Calibration lacks spatial coverage")
    return dict(mean=mean, scale=scale, weight=weight)

def calibrate(native_centers, cal):
    xy = design(native_centers, cal["mean"], cal["scale"]) @ cal["weight"]
    return unit(np.c_[xy, np.ones(len(xy))])

def summarize(pred_ray, reference_ray, reference_valid, reported_valid):
    err = error_deg(pred_ray, reference_ray)
    eligible = np.asarray(reference_valid, bool)
    emitted = np.asarray(reported_valid, bool)
    scored = eligible & emitted & np.isfinite(err)
    x = err[scored]
    return dict(mean_deg=float(x.mean()) if len(x) else None,
                p90_deg=float(np.percentile(x,90)) if len(x) else None,
                scored=int(scored.sum()), eligible=int(eligible.sum()),
                coverage=float(scored.sum()/max(eligible.sum(),1)),
                false_valid_on_invalid=int((~eligible & emitted).sum()))

def masked_ray_loss(pred, target, valid):
    """Train on chord distance; filter NaNs BEFORE all differentiable arithmetic."""
    import torch
    mask = valid & torch.isfinite(target).all(-1)
    p, t = pred[mask], target[mask]
    if not len(p): return p.sum()
    p = torch.nn.functional.normalize(p, dim=-1)
    t = torch.nn.functional.normalize(t, dim=-1)
    return (p-t).square().sum(-1).mean()

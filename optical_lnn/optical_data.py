"""Read-only adapter for the F500 optical cache and its two scoring populations."""
import hashlib
import importlib
import sys
from pathlib import Path

import numpy as np
import torch

from temporal_head import windows

TRAIN = [1, *range(4, 21)]
VAL = [2, 21, 22, 23]
TEST = [3, 24, 25, 26, 27]
SOURCE = Path("F:/Programs/Eye_gaze/Eye_gaze_v0.9.500")
HASHES = {
    "experiments/ssm/best.pt": "f3867ad7a2e3abc73c40fe33ce06065208bc4e221e3c6ea71216e5d3d7aa2387",
    "data/targets.npz": "33500886ea1348778fe47e05386f9b86f5ec6f4cc467031879cc67dea15e36bc",
    "data/ssm_visibility/features.npy": "1f3812d37ceaa851b5f463fe1e462d7e240f2e1f3c9ef732b9cc5596f4f94a40",
    "data/ssm_visibility/center.npy": "6e2b3fcc8a155e45d2061df0716449249252eb0ce08cd59d557dc60a371ac1ea",
    "data/ssm_visibility/original_quality.npy": "3cc6c7c257218cef407dc27fe185219a3d68aa1815401555f3c95dee273cad01",
    "train.py": "336cbed0c6cea40ec4bb6109d14d8fe41b2dc3b7ed7036c288b9409aecd90bcb",
}
LEGACY_HASH = "3d54175d4a38ae866ece8a9b3c50fe3badb1c9cb5566cb5995a6578b8299f732"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def legacy_rows(root, va):
    # Only the eight pre-existing VAL index files, never event packets or TEST.
    indices = []
    for u in VAL:
        for e in (0, 1):
            path = root / f"data/ssm_packet_bridge/user{u}_eye{e}/queries.npz"
            with np.load(path) as z:
                indices.append(z["queries"][:, 0])
    q = np.concatenate(indices)
    mask = np.isin(va, q)
    if (len(q) != 37795 or mask.sum() != 37795 or
            hashlib.sha256(mask.astype("uint8").tobytes()).hexdigest() != LEGACY_HASH):
        raise ValueError("Historical optical scoring population changed")
    return torch.from_numpy(mask)


class Data:
    def __init__(self, root):
        for path, expected in HASHES.items():
            if digest(root / path) != expected:
                raise ValueError(f"F500 source or cache changed: {path}")
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(root))
        self.f500 = importlib.import_module("train")
        if Path(self.f500.__file__).resolve() != root / "train.py":
            raise RuntimeError("Wrong trainer import")
        with np.load(root / "data/targets.npz") as z:
            labels = {k: z[k] for k in z.files if k != "nominal"}
        self.tr = torch.from_numpy(np.flatnonzero(labels["split"] == 0))
        self.va = torch.from_numpy(np.flatnonzero(labels["split"] == 1))
        self.y = {k: torch.from_numpy(v) for k, v in labels.items()}
        if (len(self.tr) != 261663 or len(self.va) != 41969 or len(labels["user"]) != 303632
                or self.y["user"][self.tr].unique().tolist() != TRAIN
                or self.y["user"][self.va].unique().tolist() != VAL):
            raise ValueError("User split or sample count mismatch")
        self.legacy = legacy_rows(root, self.va.numpy())
        self.ids, self.dt, self.last = windows(labels)
        files = ("features", "center", "original_quality")
        self.x = torch.from_numpy(np.concatenate([
            np.load(root / f"data/ssm_visibility/{key}.npy") for key in files], axis=1))
        if self.x.shape != (303632, 53) or not torch.isfinite(self.x).all():
            raise ValueError("Invalid optical cache")
        scale, self.mean = torch.std_mean(self.x[self.tr], dim=0)
        self.scale = scale.clamp_min(1e-4)
        freq = torch.bincount(self.y["quality"][self.tr].long(), minlength=3).float()
        weight = freq.clamp_min(1).rsqrt()
        self.qweight = weight / weight.mean()
        motion = self.y["motion"][self.tr]
        self.high = float(torch.quantile(motion[torch.isfinite(motion)], .75))
        self.counts = torch.bincount(self.y["user"][self.tr])

    def inputs(self, i, device):
        return tuple(v.to(device) for v in (self.x[self.ids[i]], self.dt[i], self.last[i]))

    def target(self, i, device):
        return {k: self.y[k][i].to(device)
                for k in (*self.f500.CAL_KEYS, "reference", "geometry", "quality")}

    @torch.no_grad()
    def score(self, center, prob, path=None):
        b = self.target(self.va, "cpu")
        user = self.y["user"][self.va]
        ref, quality = b["reference"], b["quality"]
        known = torch.isfinite(ref).all(1)
        if int(known.sum()) != 39020 or int((known & self.legacy).sum()) != 35714:
            raise ValueError("Finite-reference population changed")
        ray = self.f500.mixed_ray(center, b)
        err = self.f500.angle(ray, ref)
        if not torch.isfinite(err[known]).all() or not torch.isfinite(prob).all():
            raise ValueError("Invalid predictions")
        err[~known] = torch.nan
        emit = prob.argmax(dim=1) == 0
        high = self.y["motion"][self.va] >= self.high
        rows = []
        for u in VAL:
            good = known & (user == u)
            accepted = good & emit
            rows.append(dict(user=u, references=int(good.sum()),
                             all_deg=float(err[good].mean()),
                             high_deg=float(err[good & high].mean()),
                             legacy_deg=float(err[good & self.legacy].mean()),
                             coverage=float(emit[good].float().mean()),
                             emitted_deg=float(err[accepted].mean()) if accepted.any() else None))
        m = {k: float(np.mean([row[k] for row in rows]))
             for k in ("all_deg", "high_deg", "legacy_deg", "coverage")}
        m.update(per_user=rows, blink_pass=float(emit[quality == 1].float().mean()),
                 unknown_pass=float(emit[quality == 2].float().mean()),
                 confusion=torch.bincount(quality.long()*3 + prob.argmax(1),
                                          minlength=9).reshape(3, 3).tolist())
        if path is not None:
            observed = ray.clone()
            observed[~emit] = torch.nan
            np.savez_compressed(path, center=center, quality_probability=prob, error=err,
                                observed_ray=observed, legacy=self.legacy, ray=ray,
                                **{k: self.y[k][self.va] for k in ("user", "eye", "index", "timestamp")})
        return m

    def baseline(self):
        base = self.x[self.va]
        m = self.score(base[:, 48:50], base[:, 50:])
        if abs(m["all_deg"]-1.27056167) > 1e-5 or abs(m["legacy_deg"]-1.20334414) > 1e-5:
            raise ValueError("Optical baseline replay failed")
        return m

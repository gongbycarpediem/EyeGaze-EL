"""Re-score fixed self-collected predictions. Motion calibration is diagnostic ONLY."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

# Use a single sequential BLAS backend with the older project SciPy and local Torch.
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
from project_paths import PROJECT, RESEARCH
OLD = RESEARCH
sys.path.insert(0, str(OLD / "Eye_gaze_v0.9.499"))
sys.path.extend(str(OLD / name) for name in ["Eye_gaze_v0.9.12/deps", "Eye_gaze_v0.9.443"])
sys.path.append(str(PROJECT))
from probe_geometry_train import sphere, quad
from angular_metrics import unit, error_deg
from joint_user_batches import mixed_ray
from sphere_batch_mapping import calibration_fields

torch.set_num_threads(2)
MODES = ("original", "masked", "adapt", "masked_adapt")
SPLITS = {"val": ((20, 23), (24, 27)), "late": ((28, 31), (32, 40))}
OUT = ROOT / "angular"


def save_table(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def load_records():
    with np.load(ROOT / "inputs.npz") as d:
        ids, ticks, centers = d["I"], d["T"], d["Y"]
    assert len(set(zip(ids, ticks))) == len(ids) == 43248
    pred = {}
    for mode in MODES:
        a = np.loadtxt(ROOT / (mode + "_prediction.csv"), delimiter=",", skiprows=1)
        np.testing.assert_array_equal(a[:, :2], np.c_[ids, ticks])
        np.testing.assert_allclose(a[:, 2:4], centers, atol=1e-5)
        assert np.isfinite(a).all()
        pred[mode] = a[:, 4:]
    records = {}
    with zipfile.ZipFile(ROOT / "archives/success.zip") as z:
        for i in range(1, 41):
            p = f"success/record_{i:03}/"
            def tab(n):
                return list(csv.DictReader(z.read(p+n+".csv").decode("utf-8-sig").splitlines()))
            m = json.loads(z.read(p+"metadata.json"))
            tm = json.loads(z.read(p+"speck_timing.json"))
            pr, labels = tab("presentation"), tab("gaze_labels_left")
            assert hashlib.sha256(z.read(p+"gaze_labels_left.csv")).hexdigest() == m["left_labels_sha256"]
            assert m["subject"] == 1 and m["recorded_eye"] == "left" and m["trajectory_type"] == "circle"
            assert len(pr) == m["expected_frames"] and len(labels) == m["stimulus_frames_per_cycle"]
            frames = np.array([int(a["stimulus_frame"]) for a in pr])
            np.testing.assert_array_equal(frames, np.arange(len(pr)) % len(labels))
            xy = np.array([[float(r[k]) for k in ("x_mm", "y_mm")] for r in labels])
            angles = np.array([[float(r[k]) for k in ("yaw_deg", "pitch_deg")] for r in labels])
            np.testing.assert_allclose(angles[frames], [[float(r["yaw_deg"]),float(r["pitch_deg"])] for r in pr], atol=1e-6)
            x,y,d = m["left_eye_label_geometry"]["left_iris_center_mm_camera_axes"]
            # Right, up, forward. Verify Euler convention from physical geometry before use.
            rays = unit(np.c_[xy[:,0]+x, xy[:,1]+y, np.full(len(xy),d)])
            check = np.degrees(np.c_[np.arctan2(rays[:,0],rays[:,2]), np.arcsin(rays[:,1])])
            np.testing.assert_allclose(check,angles,rtol=0,atol=5.1e-7)
            # EBV screen basis has the vertical coordinate increasing downwards.
            rays[:,1] *= -1
            xy[:,1] *= -1
            nominal = unit(np.c_[xy, np.full(len(xy),float(m["geometry"]["view_distance_mm"]))])
            start = np.array([int(f["submit_after_ns"]) for f in pr],dtype=np.int64)
            idx = np.flatnonzero(ids==i)
            host = int(tm["stopwatch_start_host_estimate_ns"]) + ticks[idx].astype(np.int64)*1000
            assert np.all(np.diff(start)>0) and np.all(np.diff(host)>0)
            assert start[0] <= host[0] and host[-1] < int(m["playback_end_host_ns"])
            records[i] = dict(start=start, idx=idx, host=host, xy=xy[frames], ray=rays[frames],
                              nominal=nominal[frames], angle=angles[frames])
    return ids, ticks, centers, pred, records


def pair(records, bounds, lag=0, basis="ray"):
    rows, xy, rays, frame = [], [], [], []
    for i in range(bounds[0],bounds[1]+1):
        rec = records[i]
        j = np.searchsorted(rec["start"], rec["host"] - lag*1000000, side="right")-1
        ok = j>=0
        rows.append(rec["idx"][ok])
        xy.append(rec["xy"][j[ok]])
        rays.append(rec[basis][j[ok]])
        frame.append(j[ok])
    return tuple(np.concatenate(a) for a in (rows,xy,rays,frame))


def fit(records, centers, bounds, lag=0, basis="ray"):
    idx, xy, obs, _ = pair(records,bounds,lag,basis)
    unique, group = np.unique(xy, axis=0, return_inverse=True)
    group = group.ravel()
    # Each distinct stimulus position receives equal weight. Eye origin estimates
    # vary across recordings, so use a normalized median direction per target.
    c = np.array([np.median(centers[idx[group==k]],0) for k in range(len(unique))],float)
    g = unit(np.array([np.median(obs[group==k],0) for k in range(len(unique))]))
    assert len(c) >= 6
    model = dict(sphere=sphere(c,g), calibration=quad(c,g))
    return model, dict(n_cal=len(idx), n_targets=len(c), scale_px=float(model["sphere"]["scale"]),
                       fit_residual_px=model["sphere"]["fit_residual"],
                       condition=float(np.linalg.cond(np.c_[g,np.ones(len(g))])))


def rays_for(c,model):
    params = {k:torch.from_numpy(v) for k,v in calibration_fields(model,len(c)).items()}
    out = mixed_ray(torch.as_tensor(c,dtype=torch.float32),params).numpy()
    assert np.isfinite(out).all()
    np.testing.assert_allclose(np.linalg.norm(out,axis=1),1,atol=2e-6)
    return out


def angles(a,b):
    e = error_deg(a,b)
    p,q = unit(a),unit(b)
    alt = 2*np.degrees(np.arctan2(np.linalg.norm(p-q,axis=1),np.linalg.norm(p+q,axis=1)))
    np.testing.assert_allclose(e,alt,atol=1e-9,rtol=0)
    return e


def stats(e):
    assert np.isfinite(e).all()
    return dict(mean_deg=e.mean(),median_deg=np.median(e),p90_deg=np.percentile(e,90),p95_deg=np.percentile(e,95))


def evaluate():
    OUT.mkdir(exist_ok=True)
    ids,ticks,centers,pred,records = load_records()
    rows, by_record, checks, samples, calibrations = [], [], [], [], {}
    for name,(cal,test) in SPLITS.items():
        idx,_,screen,frame = pair(records,test)
        assert cal[1]<test[0] and len(idx)=={"val":4977,"late":7349}[name]
        models = {k:v[idx] for k,v in pred.items()}
        ci = pair(records,cal)[0]
        models["cal_mean"] = np.broadcast_to(centers[ci].astype(float).mean(0),(len(idx),2)).copy()
        models["manual"] = centers[idx]
        model,info = fit(records,centers,cal)
        calibrations[name] = dict(fit_records=cal,eval_records=test,**info,model=model)
        ref = rays_for(centers[idx],model)
        errors = {}
        print(name,info)
        for mode,points in models.items():
            ray = rays_for(points,model)
            err,screen_err = angles(ray,ref),angles(ray,screen)
            s = model["sphere"]
            outside = np.linalg.norm(points-s["offset"],axis=1)>s["scale"]
            errors[mode]=(err,screen_err)
            row = dict(split=name,mode=mode,n=len(idx),**stats(err),
                       screen_mean_deg=screen_err.mean(),screen_p95_deg=np.percentile(screen_err,95),
                       outside_sphere=int(outside.sum()))
            rows.append(row)
            print(mode,round(err.mean(),3),round(screen_err.mean(),3),outside.sum())
            for rec in np.unique(ids[idx]):
                r = ids[idx]==rec
                by_record.append(dict(record=rec,**dict(row,n=int(r.sum()),**stats(err[r]),
                               screen_mean_deg=screen_err[r].mean(),screen_p95_deg=np.percentile(screen_err[r],95),
                               outside_sphere=int(outside[r].sum()))))
        for k,j in enumerate(idx):
            item = dict(split=name,record=ids[j],device_time_us=ticks[j],presentation_frame=frame[k])
            for mode,(e,se) in errors.items():
                item[mode+"_vs_pupil_deg"] = round(e[k],6)
                item[mode+"_vs_screen_deg"] = round(se[k],6)
            samples.append(item)
        variants = [(cal,lag,"ray") for lag in [0,100,200,300]]
        variants += [((cal[0],cal[0]+1),0,"ray"),((cal[1]-1,cal[1]),0,"ray"),(cal,0,"nominal")]
        for bounds,lag,basis in variants:
            rec = dict(split=name,cal_ids=f"{bounds[0]}-{bounds[1]}",cal_lag_ms=lag,basis=basis)
            try:
                other, support = fit(records,centers,bounds,lag,basis)
            except ValueError as ex:
                checks.append(dict(rec,status=str(ex)))
                continue
            r = rays_for(centers[idx],other)
            scores = {k+"_deg":angles(rays_for(v,other),r).mean() for k,v in models.items() if k!="manual"}
            checks.append(dict(rec,status="ok",**support,**scores))
    save_table("summary.csv",rows)
    save_table("by_record.csv",by_record)
    save_table("sensitivity.csv",checks)
    save_table("samples.csv",samples)
    (OUT/"temporary_calibration.json").write_text(json.dumps(calibrations,indent=2,allow_nan=False,
          default=lambda v:v.tolist()),encoding="utf-8")


if __name__=="__main__":
    evaluate()

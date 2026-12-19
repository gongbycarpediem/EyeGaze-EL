"""Audit complete training runs and score uniform three-seed center ensembles."""
import argparse
import json
import statistics
from pathlib import Path
import numpy as np
import torch

from optical_data import Data, SOURCE, TRAIN, VAL, digest
from fit_optical import HERE, save


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def audit(d,folder):
    q=load(folder/"protocol.json")
    h=load(folder/"history.json")
    result=load(folder/"complete.json")
    assert not q["test_opened"] and not result["test_opened"]
    assert q["train"]==TRAIN and q["val"]==VAL and q["frames"]==[261663,41969]
    assert len(h)==result["epochs"] and h[-1]["action"]=="converged"
    assert [r["halves"] for r in h if r["action"]=="rollback"]==list(range(1,6))
    counts={str(u):int(d.counts[u]) for u in TRAIN}
    assert all(x["by_user"]==counts and x["seen"]==261663 and x["updates"]==512 for x in h)
    assert all(np.isfinite(x["loss"]) and np.isfinite(x["max_norm"]) for x in h)
    assert h[result["best_epoch"]-1]["val"] == result["selected"]
    assert all(digest(HERE/k)==v for k,v in q["code"].items())
    ck=torch.load(folder/"last.pt",map_location="cpu",weights_only=True)
    best=torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
    assert ck["history"]==h and ck["best"]["epoch"]==best["epoch"]==result["best_epoch"]
    torch.testing.assert_close(ck["best"]["model"],best["model"],rtol=0,atol=0)
    assert len(ck["optimizer"]["state"])>0
    idx=d.va
    with np.load(folder/"predictions.npz") as p:
        for key in ("user","eye","index","timestamp"):
            assert np.array_equal(d.y[key][idx],p[key])
        assert np.array_equal(d.x[idx,50:],p["quality_probability"])
        assert np.array_equal(d.legacy,p["legacy"])
        assert np.array_equal(d.y["reference"][idx].isfinite().all(1),np.isfinite(p["error"]))
        assert np.isnan(p["observed_ray"][np.argmax(p["quality_probability"],axis=1)!=0]).all()
        center=torch.from_numpy(p["center"])
        val=d.score(center,d.x[idx,50:])
    assert result["selected"]==val
    return dict(seed=q["seed"],epoch=result["best_epoch"],epochs=len(h),val=val,
                median_epoch_s=statistics.median(r["seconds"] for r in h),
                parameters=q["parameters"],weights_hash=digest(folder/"best.pt")),center


def summarize(rows):
    scores=[r["val"] for r in rows]
    def agg(values):
        return dict(mean=statistics.mean(values),sd=statistics.stdev(values) if len(values)>1 else None)
    out={k:agg([v[k] for v in scores]) for k in ("all_deg","legacy_deg","high_deg","coverage")}
    out["per_user"]=[dict(user=u,**agg([v["per_user"][i]["all_deg"] for v in scores]))
                     for i,u in enumerate(VAL)]
    return out


def main(families,outfile):
    torch.set_num_threads(2)
    d=Data(SOURCE.resolve())
    info=dict(test_opened=False,baseline=d.baseline(),families={},runs=0,epochs=0)
    for group in families:
        root=HERE/(group+"_runs")
        status=load(root/"status.json")
        paths=sorted(root.glob("*/complete.json"))
        if status["status"]=="completed":
            assert len(paths)==len(status["models"])
        by_name={}
        for path in paths:
            name=path.parent.name.rsplit("_",1)[0]
            r,c=audit(d,path.parent)
            by_name.setdefault(name,[]).append((r,c))
            info["runs"]+=1
            info["epochs"]+=r["epochs"]
        arms={}
        for name,samples in by_name.items():
            rows,centers=zip(*samples)
            agg=summarize(rows)
            item=dict(rows=rows,aggregate=agg)
            if len(rows)==3:
                assert [r["seed"] for r in rows]==[3407,3408,3409]
                avg=torch.stack(centers).mean(0)
                item["ensemble"]=d.score(avg,d.x[d.va,50:])
            arms[name]=item
            print(group,name,len(rows),round(agg["all_deg"]["mean"],6),
                  round(agg["high_deg"]["mean"],6),
                  round(item["ensemble"]["all_deg"],6) if "ensemble" in item else "-")
        info["families"][group]=dict(status=status["status"],arms=arms)
    print("fits",info["runs"],"audited full epochs",info["epochs"])
    # A single pre-specified uniform combination. No fitted weights or
    # per-user routing. Pair the two selected LNN types with their controls.
    if "fixedcheck" in families and info["families"]["fixedcheck"]["status"]=="completed":
        combos={}
        for mode, spec in (
             ("history", [("motion","reflect4"), ("symmetry","plain_reflect4_fixed")]),
             ("repeat", [("motion","reflect4_repeat"), ("fixedcheck","plain_reflect4_fixed_repeat")])):
            pred=[]
            for fam,tag in spec:
                for seed in (3407,3408,3409):
                    path=HERE/(fam+"_runs")/f"{tag}_{seed}"/"predictions.npz"
                    with np.load(path) as z:
                        pred.append(torch.from_numpy(z["center"]))
            combos[mode]=d.score(torch.stack(pred).mean(0),d.x[d.va,50:])
        info["uniform_six"]=combos
    save(outfile,info)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--families",nargs="+",default=["liquid","native","robust"])
    p.add_argument("--out",type=Path,default=HERE/"lnn_results.json")
    a=p.parse_args()
    main(a.families,a.out)

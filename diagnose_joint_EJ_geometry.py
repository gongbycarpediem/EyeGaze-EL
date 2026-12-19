"""CPU-only same-query E/J diagnostic: current CNN, held anchor and CAL mapping."""
from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
import torch
from train_full_anchor import tensor_ray,angle
from sphere_calibration import tensor_sphere
from prepare_full_training import read,save

R=Path(__file__).resolve().parent

def quad(x,cal):
    n=len(x)
    args=[torch.as_tensor(np.asarray(cal[k],np.float32)).expand(n,*np.asarray(cal[k]).shape) for k in ('mean','scale','weight')]
    return tensor_ray(torch.from_numpy(x.astype(np.float32)),*args)

def sphere(x,m):
    return tensor_sphere(torch.from_numpy(x.astype(np.float32)),m['sphere']) if m.get('sphere') else quad(x,m['calibration'])

def main():
    torch.set_num_threads(1)
    variants={}
    inv={v:read(R/f'experiments/full_real_hybrid_{v}_joint_users/cache_inventory.json')['entries'] for v in ['E','J']}
    lookup={v:{(m['user'],m['eye']):m for m in inv[v] if m['role']=='validation'} for v in inv}
    counts=[]
    for key in sorted(lookup['E']):
        arrays={}
        for v in inv:
            m=lookup[v][key]
            with np.load(Path(m['path'])/'queries.npz') as z:arrays[v]=dict(z)
        for field in ['frame','age','geometry_target','windows','packet_end']:
            assert np.array_equal(arrays['E'][field],arrays['J'][field]),(key,field)
        assert lookup['E'][key]['calibration']==lookup['J'][key]['calibration']
        assert lookup['E'][key]['sphere']==lookup['J'][key]['sphere']
        counts.append(dict(user=key[0],eye=key[1],queries=len(arrays['E']['frame'])))
        for v,d in arrays.items():
            m=lookup[v][key];acc=variants.setdefault(v,{}).setdefault(key[0],{})
            for mapping,fun in [('quadratic',lambda x:quad(x,m['calibration'])),('sphere',lambda x:sphere(x,m))]:
                ref=fun(d['geometry_target'])
                for kind,field in [('fresh','fresh'),('held_anchor','center')]:
                    e=angle(fun(d[field]),ref).numpy()
                    acc.setdefault(f'{mapping}_{kind}_deg',[]).append(e)
            if m.get('sphere'):
                q=(d['fresh'].astype(np.float64)-np.asarray(m['sphere']['offset']))/m['sphere']['scale']
                acc.setdefault('fresh_outside_sphere_disk',[]).append((q*q).sum(1)>1.)
            acc.setdefault('age_ms',[]).append(d['age']*1000)
    table={}
    for v,users in variants.items():
        rows=[]
        for u,acc in sorted(users.items()):
            row=dict(user=u,queries=sum(len(x) for x in acc['age_ms']))
            for field,parts in acc.items():
                values=np.concatenate(parts)
                row[field]=float(values.mean())
                if field=='fresh_outside_sphere_disk':row['fresh_outside_count']=int(values.sum())
            rows.append(row)
        table[v]=dict(per_user=rows,subject_macro={field:float(np.mean([x[field] for x in rows])) for field in rows[0] if field not in ['user','queries','fresh_outside_count']})
    full=read(R/'experiments/full_joint_users_pipeline/comparison.json')
    report=dict(utc=datetime.now(timezone.utc).isoformat(),same_queries=True,per_eye_counts=counts,
        same_geometry_targets_and_CAL=True,variants=table,full_replay_variants=full['variants'],
        inference='Distinguish calibration-map ranking from stale-anchor/event reconstruction. These fresh-image diagnostics ingest the current frame and are not the causal event-only-between-anchors policy.',
        next_hypothesis='Use the same sphere CAL angular metric for CNN checkpoint selection and downstream SNN/full replay; existing CNN phase selects on the older quadratic metric.',
        CPU_only=True,test_opened=False)
    save(R/'experiments/joint_EJ_geometry_diagnostic.json',report)
    print(json.dumps(table,indent=2))

if __name__=='__main__':main()

"""TRAIN-only kinematic soft supervision. No change to raw events or query support."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from prepare_full_training import read,save,stop
from sphere_calibration import tensor_sphere
from angular_metrics import calibrate
from physiology_joint_moe import motion_soft_targets

R=Path(__file__).resolve().parent
OUT=R/'data/full_physiology_L'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    inventory=read(R/'experiments/full_real_hybrid_E_joint_users/cache_inventory.json')['entries']
    sources={(e['user'],e['eye']):e for e in read(R/'experiments/full_training_inventory.json')['entries']}
    rows=[];all_speed=[];all_target=[]
    for m in inventory:
        if m['role']!='train':continue
        stop();entry=sources[(m['user'],m['eye'])]
        with np.load(entry['index']) as z:d=dict(z)
        with np.load(Path(m['path'])/'queries.npz') as z:q=dict(z)
        ids=q['frame'];anchors=q['windows'][q['window_id'],2]
        assert (d['subject_role'][ids]=='train').all() and (d['subject_role'][anchors]=='train').all()
        assert (d['quality_label'][ids]==0).all() and (d['quality_label'][anchors]==0).all()
        def rays(v):
            if m.get('sphere') is not None:return tensor_sphere(torch.from_numpy(v.copy()).float(),m['sphere'])
            return torch.from_numpy(calibrate(v,m['calibration'])).float()
        a=rays(d['geometry_native'][anchors,:2]);b=rays(q['geometry_target'])
        amp=torch.atan2(torch.linalg.cross(a,b).norm(dim=1),(a*b).sum(1))*180/np.pi
        age=torch.from_numpy(q['age'])
        speed=amp/age.clamp_min(.001)
        target=motion_soft_targets(speed)
        assert torch.isfinite(speed).all() and torch.isfinite(target).all()
        dest=OUT/f"user{m['user']}_eye{m['eye']}.npz"
        np.savez_compressed(dest,frame=ids,window_id=q['window_id'],speed=speed.numpy(),motion_soft=target.numpy())
        rows.append(dict(user=m['user'],eye=m['eye'],queries=len(ids),path=str(dest)))
        all_speed.append(speed.numpy());all_target.append(target.numpy())
    speed=np.concatenate(all_speed);target=np.concatenate(all_target)
    mass=target.mean(0);weight=np.clip(1/np.sqrt(mass),.5,4);weight/=weight.mean()
    assert len(rows)==36 and len(speed)==236047
    save(OUT/'complete.json',dict(entries=rows,queries=len(speed),train_users=18,soft_class_mass=mass.tolist(),
        class_weight=weight.tolist(),speed_quantiles_deg_s={str(p):float(np.percentile(speed,p)) for p in [10,25,50,75,90,99]},
        soft_thresholds_deg_s=[5,30],log_speed_softness=.6,
        supervision='TRAIN-only sphere-CAL reference net displacement / real elapsed seconds since anchor; no invalid interval crossing.',
        labels='stable/slow/fast motion proxies at image sampling rate, not true saccade onset/peak or clinical labels.',
        inference='No target speed, geometry or labels supplied to model. Router reads causal event summaries + past CNN + IF state.',
        sources=['https://pubmed.ncbi.nlm.nih.gov/32643061/','https://pubmed.ncbi.nlm.nih.gov/16555070/'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),test_opened=False))
    print(dict(TRAIN_queries=len(speed),soft_class_mass=mass.tolist()),flush=True)

if __name__=='__main__':main()

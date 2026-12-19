"""Use the frozen downstream CAL mapping for pooled CNN examples as well."""
from pathlib import Path
import numpy as np
import torch
from joint_user_batches import mixed_ray
from prepare_full_training import read

R=Path(__file__).resolve().parent
CAL_KEYS=('mean','scale','weight','sphere_offset','sphere_inverse_scale','sphere_sign','sphere_rotation','sphere_valid')

def calibration_lookup():
    rows=read(R/'experiments/full_real_hybrid_E_joint_users/cache_inventory.json')['entries']
    assert len(rows)==44 and all(m['role'] in ('train','validation') for m in rows)
    return {(m['user'],m['eye']):m for m in rows}

def calibration_fields(meta,n):
    sp=meta.get('sphere')
    values={k:np.asarray(meta['calibration'][k],np.float32) for k in ('mean','scale','weight')}
    values.update(sphere_offset=np.asarray(sp['offset'] if sp else [0.,0.],np.float32),
        sphere_inverse_scale=np.asarray([1./sp['scale'] if sp else 1.],np.float32),
        sphere_sign=np.asarray([sp['sign'] if sp else 1.],np.float32),
        sphere_rotation=np.asarray(sp['rotation'] if sp else np.eye(3),np.float32),
        sphere_valid=np.asarray(sp is not None,bool))
    return {k:np.broadcast_to(v,(n,*v.shape)).copy() for k,v in values.items()}

def mapped_ray(center,data,ids):
    return mixed_ray(center.float(),{k:data[k][ids] for k in CAL_KEYS})

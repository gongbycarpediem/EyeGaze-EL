"""Effective weak-perspective gaze-sphere calibration, fitted on designated CAL only."""
import numpy as np
import torch
from torch.nn import functional as F
from probe_geometry_train import sphere,median_targets

def calibration_for(entry):
    with np.load(entry['index']) as z:d={k:z[k] for k in z.files}
    mask=d['calibration_fit_window']&d['quality_valid']&np.isfinite(d['geometry_native']).all(1)
    c,g,ids=median_targets(d,mask)
    if len(c)<6:return None,dict(targets=len(c),fallback='original affine/quadratic; fewer than six CAL targets')
    m=sphere(c,g)
    return {k:(v.tolist() if isinstance(v,np.ndarray) else float(v)) for k,v in m.items()},dict(targets=len(c),fit_frame_ids=ids,only_designated_CAL=True)

def tensor_sphere(center,m):
    offset=center.new_tensor(m['offset']);rotation=center.new_tensor(m['rotation'])
    q=(center-offset)/m['scale']
    q=q/torch.sqrt((q*q).sum(1,keepdim=True).clamp_min(1.))
    # Finite gradient at horizon, epsilon changes ray by <= .058 deg at horizon.
    z=m['sign']*torch.sqrt((1-(q*q).sum(1,keepdim=True)).clamp_min(0)+1e-6)
    return F.normalize(torch.cat([q,z],1)@rotation,dim=1)

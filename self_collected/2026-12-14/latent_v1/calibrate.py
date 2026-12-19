"""Regularized personal calibration for new mounts with independent references."""
import numpy as np
def estimate_offset(optical_deg,reference_deg,group,prior=(0.,0.),sd_prior=3.,sd_obs=2.):
    """Robust fit with one vote per fixation. Do not call with evaluation data."""
    a=np.asarray(optical_deg,float);b=np.asarray(reference_deg,float);ids=np.asarray(group)
    if a.ndim!=2 or a.shape!=b.shape or a.shape[1]!=2 or len(ids)!=len(a):
        raise ValueError('aligned Nx2 yaw and pitch required')
    good=np.isfinite(a).all(1)&np.isfinite(b).all(1)
    groups=np.unique(ids[good])
    if len(groups)<5:raise ValueError('at least five independent fixation groups')
    residual=np.stack([np.median((b-a)[good&(ids==i)],axis=0) for i in groups])
    points=np.stack([np.median(b[good&(ids==i)],axis=0) for i in groups])
    if np.linalg.matrix_rank(points-points.mean(0))<2:raise ValueError('insufficient 2-D target coverage')
    bias=np.array(prior,float)
    for _ in range(12):
        diff=np.linalg.norm(residual-bias,axis=1)
        w=np.minimum(1.,sd_obs*1.5/np.maximum(diff,1e-6))/(sd_obs**2)
        bias=np.clip(((w[:,None]*residual).sum(0)+np.asarray(prior)/sd_prior**2)/(w.sum()+1/sd_prior**2),-5.9,5.9)
    return bias
def personalize(checkpoint,destination,subject,offset):
    """Append/update one row in a copy. Preserve "unknown" at index 0 and the original file."""
    import torch
    from pathlib import Path
    if Path(destination).exists():raise FileExistsError(destination)
    if int(subject)<=0:raise ValueError('positive pseudonymous subject id required')
    obj=torch.load(checkpoint,weights_only=True,map_location='cpu')
    w=obj['state']['kappa.weight']
    if subject not in obj['subjects']:
        obj['count']+=1
        obj['subjects'][subject]=obj['count']
        w=torch.cat((w,torch.zeros_like(w[:1])),dim=0)
    value=torch.as_tensor(offset,dtype=w.dtype)
    if value.shape!=(2,) or not torch.isfinite(value).all() or torch.any(value.abs()>=6):raise ValueError('invalid offset')
    w[obj['subjects'][subject]]=6*torch.atanh(value/6)
    obj['state']['kappa.weight']=w
    obj['calibration_update']=dict(subject=subject,offset_deg=value.tolist())
    with Path(destination).open('xb') as f:torch.save(obj,f)

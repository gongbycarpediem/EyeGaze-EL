"""One global TRAIN-window pool, mixed users per optimizer update.

Raw N16 windows retain their internal order and separate reset boundaries.
Calibration belongs to each query, never to the whole mixed batch.
"""
import numpy as np
import torch
from torch.nn import functional as F
from train_full_anchor import tensor_ray
from train_full_hybrid_context_warm import PacketIF as BasePacketIF

QUERY_KEYS = ('center', 'context', 'nominal', 'fresh', 'age',
              'motion_proxy_deg_s', 'geometry_target')


class JointPacketIF(BasePacketIF):
    """Double prefix accumulator prevents unrelated windows shifting IF thresholds."""
    def endpoint(self,packets,starts,ends,context,age,ablate=False):
        if ablate:h=context.new_zeros(len(ends),32)
        else:
            charge=self.charges(packets)
            prefix=torch.cat([charge.new_zeros(1,32,dtype=torch.float64),charge.double().cumsum(0)],0)
            total=prefix[ends]-prefix[starts]
            hard=torch.floor(total+.5).to(charge.dtype)
            h=total.to(charge.dtype);h=h+(hard-h).detach()
        c=torch.cat([context,age[:,None]],1)
        active=self.readout(torch.cat([h/32,c],1))
        base=self.readout(torch.cat([torch.zeros_like(h),c],1))
        return 40*torch.tanh((active-base)/40),h


def mixed_ray(center, b):
    q = (center - b['sphere_offset']) * b['sphere_inverse_scale']
    q = q / torch.sqrt((q*q).sum(1, keepdim=True).clamp_min(1.))
    z = b['sphere_sign'] * torch.sqrt((1-(q*q).sum(1, keepdim=True)).clamp_min(0)+1e-6)
    spherical = F.normalize(torch.bmm(torch.cat([q,z],1)[:,None,:], b['sphere_rotation']).squeeze(1), dim=1)
    quadratic = tensor_ray(center, b['mean'], b['scale'], b['weight'])
    return torch.where(b['sphere_valid'][:,None], spherical, quadratic)


class JointWindows:
    def __init__(self, streams, device='cuda'):
        assert streams and all(s.meta['role']=='train' for s in streams)
        self.device = torch.device(device)
        self.total_packets = sum(len(s.p) for s in streams)
        self.total_queries = sum(len(s.d['frame']) for s in streams)
        self.packets = torch.empty((self.total_packets,16), dtype=torch.float32, device=self.device)
        fields = {k:[] for k in QUERY_KEYS}
        for k in ('mean','scale','weight','sphere_offset','sphere_inverse_scale','sphere_sign',
                  'sphere_rotation','sphere_valid','query_user'):
            fields[k] = []
        windows=[]; users=[]; eyes=[]; local_ids=[]; pbase=qbase=0
        for s in streams:
            d=s.d; m=s.meta; n=len(d['frame']); nw=len(d['windows'])
            for a in range(0,len(s.p),200000):
                self.packets[pbase+a:pbase+min(a+200000,len(s.p))].copy_(
                    torch.from_numpy(np.array(s.p[a:a+200000])))
            windows.append(np.stack([d['windows'][:,0]+pbase,d['windows'][:,1]+pbase,
                                     s.q0[:-1]+qbase,s.q0[1:]+qbase],1))
            users.extend([m['user']]*nw); eyes.extend([m['eye']]*nw); local_ids.extend(range(nw))
            for k in QUERY_KEYS:fields[k].append(d[k])
            for k in ('mean','scale','weight'):
                v=np.asarray(m['calibration'][k],np.float32)
                fields[k].append(np.broadcast_to(v,(n,*v.shape)))
            sp=m.get('sphere')
            for k,v in [('sphere_offset',np.asarray(sp['offset'] if sp else [0.,0.],np.float32)),
                        ('sphere_inverse_scale',np.asarray([1./sp['scale'] if sp else 1.],np.float32)),
                        ('sphere_sign',np.asarray([sp['sign'] if sp else 1.],np.float32)),
                        ('sphere_rotation',np.asarray(sp['rotation'] if sp else np.eye(3),np.float32))]:
                fields[k].append(np.broadcast_to(v,(n,*v.shape)))
            fields['sphere_valid'].append(np.full(n,sp is not None,bool))
            fields['query_user'].append(np.full(n,m['user'],np.int64))
            pbase+=len(s.p);qbase+=n
        self.windows=np.concatenate(windows).astype(np.int64)
        self.users=np.asarray(users,np.int64);self.eyes=np.asarray(eyes,np.int64)
        self.local_ids=np.asarray(local_ids,np.int64)
        self.data={k:torch.from_numpy(np.concatenate(v).copy()).to(self.device) for k,v in fields.items()}
        self.query_end=np.concatenate([s.d['packet_end']-s.d['windows'][s.d['window_id'],0] for s in streams])
        with torch.no_grad():self.data['target']=mixed_ray(self.data['geometry_target'],self.data)
        assert pbase==self.total_packets and qbase==self.total_queries
        assert int((self.windows[:,1]-self.windows[:,0]).sum())==self.total_packets
        assert int((self.windows[:,3]-self.windows[:,2]).sum())==self.total_queries

    def batch(self, ids):
        chunks=[]; query=[]; starts=[]; ends=[]; offset=0
        for wid in ids:
            a,b,q0,q1=self.windows[wid]
            chunks.append(np.arange(a,b,dtype=np.int64));qi=np.arange(q0,q1,dtype=np.int64)
            query.append(qi);starts.append(np.full(len(qi),offset,np.int64))
            ends.append(self.query_end[qi]+offset);offset+=b-a
        pi=torch.from_numpy(np.concatenate(chunks)).to(self.device)
        qi=torch.from_numpy(np.concatenate(query)).to(self.device)
        out={k:v[qi] for k,v in self.data.items()}
        out['packets']=self.packets[pi]
        out['starts']=torch.from_numpy(np.concatenate(starts)).to(self.device)
        out['ends']=torch.from_numpy(np.concatenate(ends)).to(self.device)
        return out

    def order(self, rng):
        return rng.permutation(len(self.windows))

    def describe_order(self, order, batch_size):
        assert np.array_equal(np.sort(order),np.arange(len(self.windows)))
        counts=[len(np.unique(self.users[order[a:a+batch_size]])) for a in range(0,len(order),batch_size)]
        return dict(windows=len(order),batches=len(counts),min_users_per_batch=min(counts),
                    mean_users_per_batch=float(np.mean(counts)),max_users_per_batch=max(counts),
                    mixed_batches=sum(n>1 for n in counts),
                    per_user_windows={str(u):int((self.users[order]==u).sum()) for u in np.unique(self.users)},
                    every_window_exactly_once=True)

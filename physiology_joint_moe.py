"""Motion-supervised sparse experts; visibility is a separate controller.

The motion targets are low-rate kinematic proxies, not clinical event labels.
Inference uses only the past CNN anchor and completed raw-N16 packets.
"""
from copy import deepcopy
import torch
from torch import nn
from joint_user_batches import JointPacketIF


class PhysiologyPacketIF(JointPacketIF):
    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList([deepcopy(self.readout) for _ in range(3)])
        del self.readout
        self.router = nn.Sequential(nn.LayerNorm(54), nn.Linear(54,32), nn.SiLU(), nn.Linear(32,3))
        self.motion_logits = None
        self.route_counts = None

    def warm_start(self, state):
        self.current.load_state_dict({'weight': state['current.weight']})
        head = {k.removeprefix('readout.'):v for k,v in state.items() if k.startswith('readout.')}
        for expert in self.experts:
            expert.load_state_dict(head)

    def endpoint(self, packets, starts, ends, context, age, ablate=False):
        count = (ends-starts).to(context.dtype).clamp_min(1)
        if ablate:
            h = context.new_zeros(len(ends),32)
            summary = context.new_zeros(len(ends),5)
        else:
            charge = self.charges(packets)
            prefix = torch.cat([charge.new_zeros(1,32,dtype=torch.float64),charge.double().cumsum(0)],0)
            total = prefix[ends]-prefix[starts]
            hard = torch.floor(total+.5).to(charge.dtype)
            h = total.to(charge.dtype)
            h = h+(hard-h).detach()
            # Annular signed radial flow and ring support, at the same past anchor.
            raw = packets[:,8:11].double()
            sums = torch.cat([raw.new_zeros(1,3),raw.cumsum(0)],0)
            average = ((sums[ends]-sums[starts])/count[:,None]).to(context.dtype)
            log_count = count.log1p()/10
            log_rate = (count*16/age.clamp_min(.001)).log1p()/16
            summary = torch.cat([average,log_count[:,None],log_rate[:,None]],1)
        c = torch.cat([context,age[:,None]],1)
        x = torch.cat([h/32,c],1)
        zero = torch.cat([torch.zeros_like(h),c],1)
        # Route supervision does not distort the pretrained IF representation.
        logits = self.router(torch.cat([x.detach(),summary.detach()],1))
        prob = logits.softmax(-1)
        ids = prob.argmax(-1)
        selected = prob.gather(1,ids[:,None])
        gate = selected+(torch.ones_like(selected)-selected).detach()
        raw = x.new_zeros(len(x),2)
        for i, expert in enumerate(self.experts):
            rows = torch.where(ids==i)[0]
            if len(rows):
                residual = expert(x[rows])-expert(zero[rows])
                raw = raw.index_add(0,rows,residual*gate[rows])
        self.motion_logits = logits
        self.route_counts = torch.bincount(ids,minlength=3).detach()
        return 40*torch.tanh(raw/40),h

    def budget(self):
        expert = sum(p.numel() for p in self.experts[0].parameters())
        common = sum(p.numel() for p in self.current.parameters())+sum(p.numel() for p in self.router.parameters())
        return dict(total_SNN_parameters=common+3*expert,active_SNN_parameters_per_query=common+expert,
            current_MAC_per_N16_packet=512,router_MAC_per_query=54*32+32*3,
            expert_MAC_per_query=6528,SNN_query_MAC=6528+54*32+32*3,
            experts=3,active_experts=1,scope='Linear MAC; extra 3-channel prefix/reduction, LayerNorm, nonlinear, dispatch and memory excluded. Actual timing reported separately.')


def motion_soft_targets(speed):
    # Smooth overlapping experimental priors: 5 and 30 deg/s are not diagnoses.
    z = torch.log1p(speed.clamp_min(0))
    low = torch.sigmoid((z.new_tensor(6.).log()-z)/.6)
    high = torch.sigmoid((z-z.new_tensor(31.).log())/.6)
    mid = (1-low)*(1-high)
    p = torch.stack([low,mid,high],1).clamp_min(.01)
    return p/p.sum(1,keepdim=True)


def route_loss(logits, targets, class_weight):
    weighted = targets*class_weight
    return -(weighted*logits.log_softmax(-1)).sum()/weighted.sum().clamp_min(1)

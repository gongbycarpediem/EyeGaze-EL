"""Four sparse residual experts on the shared CNN/raw-N16 SNN trunk.

This first capacity experiment learns latent routes. Expert IDs are NOT yet
physiological class labels; the separate visibility controller still rejects
occlusion and resets gaze history. Physiology supervision is a later ablation.
"""
from copy import deepcopy
import torch
from torch import nn
from joint_user_batches import JointPacketIF


class SparsePacketIF(JointPacketIF):
    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList([deepcopy(self.readout) for _ in range(4)])
        del self.readout
        self.router = nn.Sequential(nn.Linear(49, 16), nn.SiLU(), nn.Linear(16, 4))
        self.balance_loss = None
        self.route_counts = None

    def warm_start(self, base_state):
        self.current.load_state_dict({'weight': base_state['current.weight']})
        weights = {k.removeprefix('readout.'): v for k, v in base_state.items()
                   if k.startswith('readout.')}
        for expert in self.experts:
            expert.load_state_dict(weights)

    def endpoint(self, packets, starts, ends, context, age, ablate=False):
        if ablate:
            h = context.new_zeros(len(ends), 32)
        else:
            charge = self.charges(packets)
            prefix = torch.cat([charge.new_zeros(1, 32, dtype=torch.float64),
                                charge.double().cumsum(0)], 0)
            total = prefix[ends] - prefix[starts]
            hard = torch.floor(total + .5).to(charge.dtype)
            h = total.to(charge.dtype)
            h = h + (hard - h).detach()
        c = torch.cat([context, age[:, None]], 1)
        x = torch.cat([h/32, c], 1)
        zero = torch.cat([torch.zeros_like(h), c], 1)
        prob = self.router(x).softmax(-1)
        ids = prob.argmax(-1)
        selected = prob.gather(1, ids[:, None])
        # Unit forward weight with a surrogate gradient for top-1 routing.
        gate = selected + (torch.ones_like(selected)-selected).detach()
        raw = x.new_zeros(len(x), 2)
        for i, expert in enumerate(self.experts):
            rows = torch.where(ids == i)[0]
            if len(rows):
                residual = expert(x[rows]) - expert(zero[rows])
                raw = raw.index_add(0, rows, residual*gate[rows])
        counts = torch.bincount(ids, minlength=4)
        self.route_counts = counts.detach()
        freq = counts.to(prob.dtype)/max(len(ids), 1)
        self.balance_loss = 4*(freq.detach()*prob.mean(0)).sum()
        return 40*torch.tanh(raw/40), h

    def budget(self):
        expert = sum(p.numel() for p in self.experts[0].parameters())
        common = sum(p.numel() for p in self.current.parameters()) + sum(p.numel() for p in self.router.parameters())
        return dict(total_SNN_parameters=common+4*expert,
                    active_SNN_parameters_per_query=common+expert,
                    current_MAC_per_N16_packet=512,
                    router_MAC_per_query=49*16+16*4,
                    expert_MAC_per_query=2*(49*64+64*2),
                    SNN_query_MAC=49*16+16*4+2*(49*64+64*2),
                    experts=4, active_experts=1,
                    scope='Includes double expert evaluation for exact zero-event hold; excludes CNN, quality, nonlinear/state/memory and dispatch costs.')

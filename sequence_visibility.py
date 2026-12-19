"""End-to-end image encoder plus causal cached-feature visibility head."""
import torch
from torch import nn
from train_full_quality_local import Gate
from temporal_visibility import VisibilityHead,encode_views


class SequenceVisibility(nn.Module):
    def __init__(self,temporal=True):
        super().__init__();self.temporal=temporal
        self.net=Gate().net
        self.head=VisibilityHead(temporal)

    def warm_start(self,state):
        self.net.load_state_dict({k.removeprefix('net.'):v for k,v in state.items() if k.startswith('net.')})
        self.head.warm_start(state)

    def query(self,d,ids):
        if self.temporal:
            count=len(ids)
            unique,undo=torch.unique(torch.cat([ids,d['prev1'][ids],d['prev2'][ids]]),sorted=True,return_inverse=True)
            features=encode_views(self,d['images'][unique].float()/255)
            f=features[undo[:count]];p=features[undo[count:2*count]];o=features[undo[2*count:]]
        else:
            f=encode_views(self,d['images'][ids].float()/255);p=o=f
        return self.head(f,p,o,d['dt1'][ids],d['dt2'][ids])

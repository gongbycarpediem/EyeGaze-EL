"""Coarse spatial context added to the full-resolution pupil CNN."""
from train_full_anchor import Anchor as BaseAnchor
from cnn_model import SharedCNN,normalize_image,centers
import torch
from torch import nn
from torch.nn import functional as F
CONTEXT_MAC=21888
ANCHOR_MAC=5876736+CONTEXT_MAC

class ContextCNN(SharedCNN):
    def __init__(self,seed=3407):
        super().__init__(seed)
        self.context=nn.Sequential(nn.Conv2d(32,16,1),nn.SiLU(),
            nn.Conv2d(16,16,3,padding=1,groups=16),nn.SiLU(),nn.Conv2d(16,16,1))
        nn.init.zeros_(self.context[-1].weight);nn.init.zeros_(self.context[-1].bias)
    def forward(self,x):
        z=self.net[:-1](normalize_image(x))
        coarse=torch.cat([F.adaptive_avg_pool2d(z,(4,6)),F.adaptive_max_pool2d(z,(4,6))],1)
        z=z+F.interpolate(self.context(coarse),size=z.shape[-2:],mode='bilinear',align_corners=False)
        logits=self.net[-1](z).flatten(1)
        features=(z.flatten(2)*logits.softmax(1)[:,None,:]).sum(2)
        return dict(logits=logits,center=centers(logits),features=features)

class Anchor(BaseAnchor):
    def __init__(self,seed=3407):
        super().__init__(seed)
        initial=self.cnn
        self.cnn=ContextCNN(seed)
        self.cnn.net.load_state_dict(initial.net.state_dict())

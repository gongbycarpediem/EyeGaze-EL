"""Spatial readout of asynchronous local SNN + temporal SSM state."""
import torch
from torch import nn
from models import AxialDiagonalSSM,ImageOutput

class LocalEventSSM(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(6,16)
        self.pos=nn.Parameter(torch.zeros(1,32,48,16))
        self.blocks=nn.ModuleList([AxialDiagonalSSM(16,False) for _ in range(2)])
        self.out=ImageOutput(16,2)
    def forward(self,x):
        h=self.input(x.float())+self.pos
        for block in self.blocks:h=block(h)
        return self.out(h)

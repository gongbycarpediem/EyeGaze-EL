import torch
from torch import nn
from signed_event_ssm import SignedEventSSM

def erase_subcell(x):
    z=x.reshape(*x.shape[:-1],4,5)
    return z.mean(-2,keepdim=True).expand_as(z).reshape_as(x)

def make_model():
    model=SignedEventSSM(False,True)
    original=model.input
    model.input=nn.Linear(20,16)
    with torch.no_grad():
        model.input.weight.copy_(original.weight[:,[0,1,2,4,5]].repeat(1,4)/4)
        model.input.bias.copy_(original.bias)
    return model

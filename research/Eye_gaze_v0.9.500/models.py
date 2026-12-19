"""Small controlled models; no external Mamba CUDA dependency on Windows."""
import torch
from torch import nn
from torch.nn import functional as F
from cnn_model import SharedCNN,normalize_image

class ImageOutput(nn.Module):
    def __init__(self,width=16,patch_size=2):
        super().__init__();self.patch_size=patch_size
        self.pixel=nn.Linear(width,patch_size**2);self.quality=nn.Linear(width,3)
        y,x=torch.meshgrid(torch.arange(64),torch.arange(96),indexing='ij')
        self.register_buffer('xy',torch.stack([(x+.5)/96*346-.5,(y+.5)/64*260-.5],-1).reshape(-1,2))
    def forward(self,h):
        b,r,c,w=h.shape;p=self.patch_size
        logits=self.pixel(h).reshape(b,r,c,p,p).permute(0,1,3,2,4).reshape(b,6144)
        prob=logits.float().softmax(1);center=prob@self.xy
        pooled=(prob.reshape(b,r,p,c,p).sum((2,4))[:,:,:,None]*h).sum((1,2))
        return dict(center=center,quality=self.quality(pooled),logits=logits,features=pooled)

class CNNControl(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn=SharedCNN(3407,phase=False);self.quality=nn.Linear(16,3)
    def forward(self,x):
        o=self.cnn(x);o['quality']=self.quality(o['features']);return o

class AxialDiagonalSSM(nn.Module):
    """Stable diagonal state-space impulse response; exact FFT parallelization.
    Each channel has a learned decay. Rows/columns scan both directions.
    Image axes are spatial, so bidirectionality does not look into future time.
    """
    def __init__(self,width=16,selective=False):
        super().__init__();self.norm=nn.LayerNorm(width)
        self.log_rate=nn.Parameter(torch.linspace(-3.,1.,width).repeat(2,1))
        self.mix=nn.Linear(width,width);self.ff=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.SiLU(),nn.Linear(width*2,width))
        self.selective=selective
        if selective:
            self.input_gate=nn.Linear(width,width);self.output_gate=nn.Linear(width,width)
            nn.init.zeros_(self.input_gate.weight);nn.init.zeros_(self.input_gate.bias)
            nn.init.zeros_(self.output_gate.weight);nn.init.zeros_(self.output_gate.bias)
    def scan_fft(self,x,axis,rate):
        v=x.movedim(axis,-2).float();n=v.shape[-2]
        a=torch.exp(-F.softplus(rate.float()))
        k=a[:,None]**torch.arange(n,device=v.device)[None,:]
        k=(1-a[:,None])*k
        length=2*n
        kernel=torch.fft.rfft(k,n=length,dim=-1).transpose(-1,-2)
        normal=1-a[None,:]**torch.arange(1,n+1,device=v.device)[:,None]
        def one(z):
            value=torch.fft.irfft(torch.fft.rfft(z,n=length,dim=-2)*kernel,n=length,dim=-2)[...,:n,:]
            return value/normal.clamp_min(1e-5)
        value=(one(v)+one(v.flip(-2)).flip(-2))*.5
        return value.movedim(-2,axis)
    def scan(self,x,axis,rate):
        # Exact recurrence lowered to one small batched matmul for 32/48 spatial positions.
        # This implementation is quadratic in axis length; it is for short eye-image axes.
        v=x.movedim(axis,-2).float();n=v.shape[-2]
        a=torch.exp(-F.softplus(rate.float()))
        i=torch.arange(n,device=x.device);delta=i[:,None]-i[None,:]
        f=(1-a[:,None,None])*a[:,None,None]**delta.clamp_min(0)[None]
        f=f*(delta>=0)[None]/(1-a[:,None,None]**(i+1)[None,:,None]).clamp_min(1e-5)
        kernel=(f+f.flip((-1,-2)))*.5
        value=torch.einsum('...jc,cij->...ic',v,kernel)
        return value.movedim(-2,axis)
    def forward(self,x):
        z=self.norm(x)
        u=z*(2*torch.sigmoid(self.input_gate(z))) if self.selective else z
        y=(self.scan(u,1,self.log_rate[0])+self.scan(u,2,self.log_rate[1]))*.5
        if self.selective:y=y*(2*torch.sigmoid(self.output_gate(z)))
        x=x+self.mix(y);return x+self.ff(x)

class VisionSSM(nn.Module):
    def __init__(self,selective=False,patch_size=2):
        super().__init__();assert patch_size in (2,4);self.patch_size=patch_size
        self.patch=nn.Linear(patch_size**2,16)
        self.pos=nn.Parameter(torch.zeros(1,64//patch_size,96//patch_size,16))
        self.blocks=nn.ModuleList([AxialDiagonalSSM(16,selective) for _ in range(2)])
        self.out=ImageOutput(16,patch_size)
    def forward(self,x):
        b=x.shape[0];p=self.patch_size;r,c=64//p,96//p
        x=normalize_image(x)
        # Reversible patch rearrangement: all source pixels remain input channels.
        h=x[:,0].reshape(b,r,p,c,p).permute(0,1,3,2,4).reshape(b,r,c,p*p)
        h=self.patch(h)+self.pos
        for block in self.blocks:h=block(h)
        return self.out(h)

class EventReadout(nn.Module):
    """Raw-event continuous state -> signed spiking features -> sparse readout.
    No image-derived ROI, anchor, feature or state reset is accepted.
    """
    def __init__(self,moe=False,input_dim=74):
        super().__init__();self.moe=moe
        self.encoder=nn.Sequential(nn.Linear(input_dim,48),nn.SiLU(),nn.Linear(48,32))
        self.shared=nn.Linear(32,5)
        if moe:
            self.router=nn.Linear(32,16)
            self.w1=nn.Parameter(torch.randn(16,32,8)*.05);self.b1=nn.Parameter(torch.zeros(16,8))
            self.w2=nn.Parameter(torch.randn(16,8,5)*.05);self.b2=nn.Parameter(torch.zeros(16,5))
        else:self.expert=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,5))
        self.register_buffer('input_mean',torch.zeros(input_dim));self.register_buffer('input_std',torch.ones(input_dim))
    def forward(self,x):
        z=torch.tanh(self.encoder((x-self.input_mean)/self.input_std))
        spike=(torch.round(z*8)/8-z).detach()+z
        if self.moe:
            scores=self.router(spike);v,ids=scores.topk(4,dim=1);weight=v.softmax(1)
            h=F.silu(torch.einsum('bi,bkij->bkj',spike,self.w1[ids])+self.b1[ids])
            correction=(torch.einsum('bki,bkij->bkj',h,self.w2[ids])+self.b2[ids])
            o=self.shared(spike)+(correction*weight[:,:,None]).sum(1)
        else:o=self.shared(spike)+self.expert(spike);ids=None
        return dict(center=torch.sigmoid(o[:,:2])*o.new_tensor([346.,260.]),quality=o[:,2:],features=spike,expert_ids=ids)

def make(name):
    if name=='cnn':return CNNControl()
    if name=='ssm':return VisionSSM(False)
    if name=='ssm_patch4':return VisionSSM(False,patch_size=4)
    if name=='ssm_gated':
        initial=torch.get_rng_state();base=VisionSSM(False);torch.set_rng_state(initial)
        gated=VisionSSM(True);gated.load_state_dict(base.state_dict(),strict=False);return gated
    if name in ('event_shared','event_moe'):return EventReadout(name=='event_moe')
    if name=='event_spatial':return EventReadout(False,586)
    raise ValueError(name)

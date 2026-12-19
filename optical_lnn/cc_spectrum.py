"""Multiscale continuous residual field in unit-ray coordinates."""
from cc_fuse import *
from zero_data import F

class Spectrum(Anchored):
    def __init__(self,arm,n):
        super().__init__(arm,n)
        nn=torch.nn
        # Isotropic random vectors on the three ray axes. No display coordinates.
        coeff=torch.randn(3,192)*torch.logspace(0.,1.8,192)[None,:]
        self.register_buffer('freq',coeff)
        self.map=nn.Sequential(nn.Linear(384,96),nn.SiLU(),nn.Linear(96,3))

    def forward(self,*args):
        out=super().forward(*args)
        flip=torch.where(args[4][:1,:1]>0,self.parity[:3],1.)
        phase=(flip*out)@self.freq
        basis=torch.cat((torch.cos(phase),torch.sin(phase)),dim=1)
        return F.normalize(out+.07*flip*self.map(basis).tanh(),dim=-1)

if __name__=='__main__':
    torch.set_num_threads(2)
    p=setup_new(train_data(),'train','field')
    models=[fit(p,'spectral',i,epochs=60,typ=Spectrum) for i in (7201,7202,7203)]
    validate(models,setup_new(val_data(),'val','field'))

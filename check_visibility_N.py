from pathlib import Path
import numpy as np
import torch
from train_full_quality_local import Gate,CACHE,OUT
from prepare_full_training import save
from sequence_visibility import SequenceVisibility
R=Path(__file__).resolve().parent

def main():
    torch.set_num_threads(1);torch.manual_seed(3407)
    ck=torch.load(OUT/'best.pt',map_location='cpu',weights_only=False)
    gate=Gate();gate.load_state_dict(ck['model'])
    x=torch.from_numpy(np.array(np.load(CACHE/'user1_eye0/views.npy',mmap_mode='r')[:8]))
    d=dict(images=x,prev1=torch.tensor([0,0,1,2,3,4,5,6]),prev2=torch.tensor([0,0,0,1,2,3,4,5]),dt1=torch.tensor([0.,.04,.04,.04,.04,.04,.04,.04]),dt2=torch.tensor([0.,0.,.04,.04,.04,.04,.04,.04]))
    ids=torch.arange(8);m=SequenceVisibility();m.warm_start(ck['model'])
    a,b=gate(x.float()/255);aa,bb,t=m.query(d,ids)
    torch.testing.assert_close(a,aa,atol=1e-5,rtol=1e-5);torch.testing.assert_close(b,bb);assert not t.any()
    loss=torch.nn.functional.cross_entropy(aa,torch.zeros(8,dtype=torch.long))+.2*bb.mean()+.05*t.square().mean();loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert sum(p.grad.abs().sum().item() for p in m.net.parameters())>0
    with torch.no_grad():m.head.change[-1].weight.normal_(0,.01)
    before=m.query(d,ids)[0].detach();d['images']=d['images'].clone();d['images'][4:]=255-d['images'][4:]
    after=m.query(d,ids)[0].detach();torch.testing.assert_close(before[:4],after[:4],atol=0,rtol=0)
    save(R/'experiments/visibility_N_preflight.json',dict(passed=True,actual_TRAIN_frames=8,checks=['C warm parity','finite nonzero encoder gradients','causality with nonzero temporal branch'],test_opened=False))
    print('N PASS warm C parity, real encoder gradients, past-only temporal features')

if __name__=='__main__':main()

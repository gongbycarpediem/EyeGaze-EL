from pathlib import Path
from datetime import datetime,timezone
import json
R=Path('F:/Programs/Eye_gaze/Eye_gaze_v0.9.499')
def write(name,s):
    p=R/name;assert not p.exists(),p;p.write_text(s,encoding='utf-8')
s=(R/'context_model.py').read_text().replace('CONTEXT_MAC=21888','CONTEXT_MAC=21888+768')
s=s.replace('        nn.init.zeros_(self.context[-1].weight)', '''        self.context_gate=nn.Conv2d(32,1,1)
        nn.init.zeros_(self.context_gate.weight);nn.init.zeros_(self.context_gate.bias)
        nn.init.zeros_(self.context[-1].weight)''')
s=s.replace('z=z+F.interpolate(self.context(coarse)', 'gain=2*torch.sigmoid(self.context_gate(coarse))\n        z=z+F.interpolate(gain*self.context(coarse)')
write('gated_context_model.py',s)
s=(R/'train_full_context_warm.py').read_text()
s=s.replace("MODE=os.environ.get('CONTEXT_WARM_MODE','frozen')", "MODE='joint'")
s=s.replace("OUT=R/f'experiments/full_real_anchor_context_warm_{MODE}'", "OUT=R/'experiments/full_real_anchor_J_gated'")
s=s.replace("f'experiments/full_anchor_context_warm_{MODE}_status.json'", "'experiments/full_anchor_J_gated_status.json'")
s=s.replace('from context_model import','from gated_context_model import')
s=s.replace("all(k.startswith('cnn.context.') for k in missing)", "all(k.startswith(('cnn.context.','cnn.context_gate.')) for k in missing)")
s=s.replace("(R/'context_model.py')", "(R/'gated_context_model.py')")
s=s.replace('same4x6 context architecture; pretrainedA local branch, zero context projection; frozen vs joint update', 'input-conditioned4x6context gain2sigmoid(Conv32to1);33extra parameters768MAC; pretrainedA local branch and zero context projection; all weights joint update')
s=s.replace('E/{MODE}', 'J/{MODE}')
write('train_full_context_gated.py',s)
s=(R/'train_full_hybrid_context_warm.py').read_text()
s=s.replace('from context_model import','from gated_context_model import')
s=s.replace("SELECTION=read(R/'experiments/full_context_warm_pipeline/selection.json')", "SELECTION={'winner':'joint'}")
s=s.replace('full_real_hybrid_E_context_warm','full_real_hybrid_J_gated').replace('full_hybrid_context_warm','full_hybrid_context_gated')
s=s.replace('A=R/f"experiments/full_real_anchor_context_warm_{SELECTION[\'winner\']}"', 'A=R/"experiments/full_real_anchor_J_gated"')
write('train_full_hybrid_context_gated.py',s)
s=(R/'replay_quality_context_warm.py').read_text().replace('train_full_hybrid_context_warm','train_full_hybrid_context_gated').replace('from context_model import','from gated_context_model import').replace('full_quality_C_context_warm','full_quality_C_context_gated')
write('replay_quality_context_gated.py',s)
write('check_gated_context.py','''from pathlib import Path
import json, torch, numpy as np
import train_full_anchor as base
from gated_context_model import Anchor,ANCHOR_MAC
from context_model import Anchor as EAnchor,ANCHOR_MAC as EMAC
from prepare_full_training import read,save
import cv2
R=Path(__file__).resolve().parent
torch.set_num_threads(1);cv2.setNumThreads(1)
e=next(e for e in read(R/'experiments/full_training_inventory.json')['entries'] if e['user']==10 and e['eye']==0)
im=np.load(e['native_images'],mmap_mode='r')
x=torch.tensor(np.stack([cv2.resize(im[i],(96,64),interpolation=cv2.INTER_AREA) for i in [100,101]])[:,None]).float()/255
a=base.Anchor().eval();m=Anchor().eval();original=torch.load(R/'experiments/full_real_anchor_A/best.pt',map_location='cpu',weights_only=False)['model'];a.load_state_dict(original)
missing,unexpected=m.load_state_dict(original,strict=False);assert not unexpected and all(k.startswith(('cnn.context.','cnn.context_gate.')) for k in missing)
with torch.no_grad():
    ao=a(x);mo=m(x)
    for k in ['logits','center','features','shape','quality']:torch.testing.assert_close(ao[k],mo[k])
    m.cnn.context[-1].weight.fill_(.001)
y=m(x);y['center'].square().mean().backward()
assert m.cnn.context_gate.weight.grad is not None and float(m.cnn.context_gate.weight.grad.abs().sum())>0
assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
assert sum(p.numel() for p in m.parameters())-sum(p.numel() for p in EAnchor().parameters())==33
mac=[0];hooks=[]
for layer in m.modules():
    if isinstance(layer,torch.nn.Conv2d):hooks.append(layer.register_forward_hook(lambda z,i,o:mac.__setitem__(0,mac[0]+o.numel()*z.in_channels*z.kernel_size[0]*z.kernel_size[1]//z.groups)))
    if isinstance(layer,torch.nn.Linear):hooks.append(layer.register_forward_hook(lambda z,i,o:mac.__setitem__(0,mac[0]+o.numel()*z.in_features)))
m(x[:1]);[h.remove() for h in hooks]
# ANGOR_MAC conventions count CNN convolution only; the existing head linears are separate.
assert ANCHOR_MAC==EMAC+768
save(R/'experiments/full_gated_context_preflight.json',dict(passed=True,initial_A_outputs_exact=True,real_TRAIN_input=True,gate_gradient_finite_nonzero=True,extra_parameters=33,extra_conv_MAC=768,CNN_conv_MAC=ANCHOR_MAC,hook_all_conv_linear_MAC=mac[0],test_opened=False,performance_claim=False))
print('PASS real TRAIN image, exact A warm initialization, input-gate gradients, extra33parameters768MAC')
''')
write('summarize_context_gated.py','''from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
R=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def main():
    results={}
    for name,cnn,snn,rp in [('E','full_real_anchor_context_warm_joint','full_real_hybrid_E_context_warm','full_quality_C_context_warm_replay'),('J','full_real_anchor_J_gated','full_real_hybrid_J_gated','full_quality_C_context_gated_replay')]:
        c=read(R/f'experiments/{cnn}/complete.json');s=read(R/f'experiments/{snn}/complete.json');v=read(R/f'experiments/{rp}/complete.json')
        ch=read(R/f'experiments/{cnn}/history.json');sh=read(R/f'experiments/{snn}/history.json')
        assert all(x['frames_seen']==261663 for x in ch if x['epoch']>0)
        assert all(x['packets_seen']==26931524 and x['queries_seen']==236047 for x in sh)
        results[name]=dict(CNN_epochs=c['epochs'],SNN_epochs=s['epochs'],offline_reference_deg=s['best_deg'],closed_loop_reference_deg=v['subject_macro_reference_deg'],nominal_deg=float(np.mean([u['nominal_deg'] for u in v['per_user']])),coverage=v['subject_macro_valid_coverage'],invalid_outputs=sum(u['invalid_outputs'] for u in v['rows']),MAC=v['logical_counted_MAC'],per_user=v['per_user'])
    for u in [2,21,22,23]:
        for eye in [0,1]:
            with np.load(R/f'experiments/full_quality_C_context_warm_replay/user{u}_eye{eye}.npz') as a,np.load(R/f'experiments/full_quality_C_context_gated_replay/user{u}_eye{eye}.npz') as b:
                for k in ['frame_index','timestamp_us','role','quality_true','quality_predicted']:assert np.array_equal(a[k],b[k])
                assert np.array_equal(np.isfinite(a['error_reference_deg']),np.isfinite(b['error_reference_deg']))
    out=dict(utc=datetime.now(timezone.utc).isoformat(),variants=results,reference_change_deg=results['J']['closed_loop_reference_deg']-results['E']['closed_loop_reference_deg'],nominal_change_deg=results['J']['nominal_deg']-results['E']['nominal_deg'],scope='Both full CNN and full rawN16 SNN from matching A warm initialization and seed3407; same original C gate/crop/support. New J CNN cannot share old A crop CNN. Accuracy trial before integrating chosen shared-refresh schedule; no automatic adoption.',test_opened=False)
    (R/'experiments/full_context_gated_pipeline/comparison.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out),flush=True)
if __name__=='__main__':main()
''')
s=(R/'run_full_shared_owner_pipeline.py').read_text().replace('full_shared_owner_pipeline','full_context_gated_pipeline')
start=s.index("    assert json.loads(");end=s.index("    save(OUT/'complete.json'",start)
s=s[:start]+'''    assert json.loads((R/'experiments/full_gated_context_preflight.json').read_text())['passed']
    run('full_CNN','train_full_context_gated.py',R/'experiments/full_real_anchor_J_gated/complete.json')
    run('full_SNN','train_full_hybrid_context_gated.py',R/'experiments/full_real_hybrid_J_gated/complete.json')
    run('full_VAL','replay_quality_context_gated.py',R/'experiments/full_quality_C_context_gated_replay/complete.json')
    run('comparison','summarize_context_gated.py',OUT/'comparison.json',gpu=False)
'''+s[end:]
write('run_full_context_gated_pipeline.py',s)
plan=dict(utc=datetime.now(timezone.utc).isoformat(),evidence='Warm E improves full closed-loop teacher-pupil reference angle for users2,21,22 in bothSNN seeds but worsensuser23 by+.131969/+.099091deg. A fixed residual context may be unhelpful for some image patterns.',hypothesis='Learn a coarse spatially varying input-conditioned residual-context strength. Do not route by userID or validation labels.',architecture='32-channel avg/max pooled4x6 features ->Conv32to1->2sigmoid gain multiplies16-channel context residual; +33parameters+768convMAC perCNN. Gaininitial1,contextprojectionzero => exactpretrainedA output.',training='All261663TRAINframes full jointCNN fromA with same loss/seed3407 asE ->all26931524rawN16packets/236047queriesperSNNepoch ->full8streamVAL same originalCgate and support.',epoch_cap=None,patience=5,halvings=5,rollback='best model/optimizer and CNN AMP scaler',continue_after_fifth=True,accuracy_trial_before_shared_clock_integration=True,test_opened=False,all_artifacts_F=True)
(R/'experiments/full_context_gated_plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
print('Prepared full J conditioned-context CNN -> full N16 SNN -> matched complete VAL')

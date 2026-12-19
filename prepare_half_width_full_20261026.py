from pathlib import Path
from datetime import datetime,timezone
import ast,json
R=Path('F:/Programs/Eye_gaze/Eye_gaze_v0.9.499')
def write(name,s):
    p=R/name;assert not p.exists(),p
    if p.suffix=='.py':ast.parse(s)
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf-8')
def change(s,a,b,n=1):
    assert s.count(a)==n,(a,s.count(a));return s.replace(a,b)
s=(R/'train_full_hybrid_context_warm.py').read_text(encoding='utf-8')
s=change(s,'full_real_hybrid_E_context_warm','full_real_hybrid_G_half')
s=change(s,'full_hybrid_context_warm_status','full_hybrid_G_half_status')
s=change(s,'nn.Linear(16,32,bias=False)','nn.Linear(16,16,bias=False)')
s=change(s,'nn.Linear(49,64)','nn.Linear(33,64)')
s=change(s,'context.new_zeros(len(ends),32)','context.new_zeros(len(ends),16)')
s=change(s,'charge.new_zeros(1,32)','charge.new_zeros(1,16)')
s=change(s,'mem=torch.zeros(32);total=torch.zeros(32)','mem=torch.zeros(16);total=torch.zeros(16)')
s=s.replace('32 bipolar','16 bipolar').replace('current16->32 tanh','current16->16 tanh')
s=change(s,'SNN_current_MAC_per_rawN16=512','SNN_current_MAC_per_rawN16=256')
s=change(s,'residual_readout_MAC_per_query=6528','residual_readout_MAC_per_query=4480')
s=change(s,"save(OUT/'protocol.json',dict(phase=","save(OUT/'protocol.json',dict(seed=3407,snn_parameters=2562,base_snn_parameters=3842,state_normalization='h/32 unchanged: signed spike counts retain original physical scale',phase=")
s=s.replace('E/2 full-recording N16 SNN after full warm-context comparison; same sphere calibration/architecture/seed','G full-recording half-width16 IF vs E32 IF; same E CNN/sphere/data/seed3407')
s=s.replace('sphere mapped teacher pupil-reference degrees; compare complete context D with complete C on identical support','sphere mapped teacher pupil-reference degrees; compare G half-width with E on identical support')
s=s.replace("next='compare frozen A and trained C under identical map on all VAL; do not reopen TEST'","next='whole VAL aligned-gate half-width comparison with E; TEST sealed'")
s=s.replace('C: Full EBV TRAIN streams','G half-width: Full EBV TRAIN streams',1)
write('train_full_hybrid_half.py',s)
s=(R/'replay_quality_aligned_warm.py').read_text(encoding='utf-8')
s=change(s,'import train_full_hybrid_context_warm as hy','import train_full_hybrid_half as hy')
s=change(s,"OUT=R/f'experiments/full_quality_E_aligned_{MODE}_replay'","OUT=R/f'experiments/full_quality_G_half_{MODE}_replay'")
s=change(s,'full_quality_E_aligned_{MODE}_replay_status.json','full_quality_G_half_{MODE}_replay_status.json')
s=change(s,'packets*512+q*6528','packets*256+q*4480')
s=s.replace('same full E sphere SNN','full G half-width16 IF sphere SNN')
write('replay_quality_half.py',s)
check='''"""CPU half-width SNN count and streaming preflight; no accuracy claim."""
import json,torch
import train_full_hybrid_half as hy
import train_full_hybrid_context_warm as base
from prepare_full_training import read,save
def main():
    hy.OUT.mkdir(parents=True,exist_ok=True);hy.check()
    model=hy.PacketIF();baseline=base.PacketIF()
    assert sum(p.numel() for p in model.parameters())==2562
    assert sum(p.numel() for p in baseline.parameters())==3842
    assert hy.CACHE==base.CACHE and hy.A==base.A and hy.N==16 and hy.STRIDE==4
    pkt=model.current.in_features*model.current.out_features
    query=2*(model.readout[0].in_features*model.readout[0].out_features+model.readout[2].in_features*model.readout[2].out_features)
    assert pkt==256 and query==4480
    rp=read(hy.R/'experiments/full_quality_E_aligned_best_replay/complete.json')
    packets=sum(r['packets'] for r in rp['rows']);outputs=sum(r['outputs'] for r in rp['rows'])
    saving=packets*(512-pkt)+outputs*(6528-query)
    evidence=dict(passed=True,snn_parameters=2562,base_snn_parameters=3842,current_MAC=256,readout_MAC=4480,base_current_MAC=512,base_readout_MAC=6528,unchanged_CNN_gate_cache=True,raw_N=16,full_TRAIN_packets=26931524,expected_whole_VAL_MAC=rp['logical_counted_MAC']-saving,whole_VAL_MAC_savings_percent=100*saving/rp['logical_counted_MAC'],scope='Same full E CNN and gate determine support/calls. Expected MAC only; complete trained replay will verify it.',test_opened=False)
    save(hy.R/'experiments/full_half_preflight.json',evidence);print(json.dumps(evidence),flush=True)
if __name__=='__main__':main()
'''
write('check_half_width.py',check)
summary='''"""Complete E/G full-data accuracy/efficiency comparison."""
from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
R=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def main():
    result={}
    for key,train,replay in [('E','full_real_hybrid_E_context_warm','full_quality_E_aligned_best_replay'),('G','full_real_hybrid_G_half','full_quality_G_half_best_replay')]:
        tr=read(R/f'experiments/{train}/complete.json');rp=read(R/f'experiments/{replay}/complete.json');hist=read(R/f'experiments/{train}/history.json')
        assert all(h['packets_seen']==26931524 and h['queries_seen']==236047 for h in hist)
        best=min(hist,key=lambda h:h['validation']['subject_macro_deg']);v=best['validation']
        result[key]=dict(epochs=tr['epochs'],best_epoch=best['epoch'],offline_reference_deg=tr['best_deg'],closed_loop_reference_deg=rp['subject_macro_reference_deg'],nominal_deg=float(np.mean([u['nominal_deg'] for u in rp['per_user']])),coverage=rp['subject_macro_valid_coverage'],invalid_outputs=sum(x['invalid_outputs'] for x in rp['rows']),logical_MAC=rp['logical_counted_MAC'],training_seconds=tr['seconds'],high_motion_proxy_macro_deg=float(np.mean([u['high_motion_proxy_deg'] for u in v['per_user']])),per_user=rp['per_user'])
    for u in [2,21,22,23]:
        for eye in [0,1]:
            with np.load(R/f'experiments/full_quality_E_aligned_best_replay/user{u}_eye{eye}.npz') as a,np.load(R/f'experiments/full_quality_G_half_best_replay/user{u}_eye{eye}.npz') as b:
                for k in ['frame_index','timestamp_us','role','quality_true','quality_predicted']:assert np.array_equal(a[k],b[k])
                assert np.array_equal(np.isfinite(a['error_reference_deg']),np.isfinite(b['error_reference_deg']))
    preflight=read(R/'experiments/full_half_preflight.json');assert result['G']['logical_MAC']==preflight['expected_whole_VAL_MAC']
    diff=result['G']['closed_loop_reference_deg']-result['E']['closed_loop_reference_deg'];high=result['G']['high_motion_proxy_macro_deg']-result['E']['high_motion_proxy_macro_deg']
    report=dict(utc=datetime.now(timezone.utc).isoformat(),variants=result,reference_change_deg=diff,nominal_change_deg=result['G']['nominal_deg']-result['E']['nominal_deg'],high_motion_proxy_change_deg=high,MAC_savings_percent=100*(1-result['G']['logical_MAC']/result['E']['logical_MAC']),snn_current_saving_percent=50,query_readout_saving_percent=100*(1-4480/6528),promising_for_second_seed=bool(diff<=.03 and high<=.10),scope='All TRAIN18 users and whole VAL4 users, same E CNN/gate/calibration/support. Practical target <=0.03deg reference and <=0.10deg high-motion proxy deterioration. Complete second seed before deployment; no fresh TEST. Wall time under shared/concurrent GPU, not isolated speed.',test_opened=False)
    (R/'experiments/full_half_pipeline/comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
'''
write('summarize_full_half.py',summary)
s=(R/'run_full_time_parallel_pipeline.py').read_text(encoding='utf-8')
s=s.replace('full_time_pipeline','full_half_pipeline')
s=s.replace('Full time-conditioned IF experiment alongside the independent matched-seed pair.','Full half-width IF experiment alongside the independent matched-seed pair.')
s=change(s,"    assert (R/'experiments/full_time_cache_inventory.json').exists()","    assert (R/'data/full_hybrid_context_warm').exists()")
s=change(s,'full_time_preflight.json','full_half_preflight.json')
s=change(s,"run('F_full_SNN','train_full_hybrid_time.py',R/'experiments/full_real_hybrid_F_time/complete.json')","run('G_full_SNN','train_full_hybrid_half.py',R/'experiments/full_real_hybrid_G_half/complete.json')")
s=change(s,"run('F_full_VAL','replay_quality_time.py',R/'experiments/full_quality_F_time_best_replay/complete.json')","run('G_full_VAL','replay_quality_half.py',R/'experiments/full_quality_G_half_best_replay/complete.json')")
s=change(s,"    run('timing_ablation','evaluate_full_time_ablation.py',R/'experiments/full_real_hybrid_F_time/timing_ablation.json')\n",'')
s=change(s,'summarize_full_time.py','summarize_full_half.py')
write('run_full_half_pipeline.py',s)
plan=dict(utc=datetime.now(timezone.utc).isoformat(),hypothesis='Full F temporal inputs are used but no net accuracy improvement; test whether E residual can be represented by half as many IF neurons, reducing SNN work with little angular degradation.',method='Full rawN16, same trained E CNN+gate+CAL; signed IF32->16 and readout49->33 input, keep64hidden and spike-count /32 normalization; seed3407',parameters=dict(base=3842,half=2562),MAC=dict(current_base=512,current_half=256,query_base=6528,query_half=4480),target=dict(reference_increase_at_most_deg=.03,high_motion_proxy_increase_at_most_deg=.10),full_train_packets_per_epoch=26931524,train_queries=236047,train_users=18,val_users=4,epoch_cap=None,patience=5,halvings=5,continue_after_fifth=True,rollback_best_model_optimizer=True,execution='parallel alongside active E4307, independent output artifacts; no duplicate training',test_opened=False)
write('experiments/full_half_plan.json',json.dumps(plan,indent=2))
print('Prepared full half-width SNN experiment')

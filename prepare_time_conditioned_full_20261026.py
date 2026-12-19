from pathlib import Path
import ast,json,hashlib
from datetime import datetime,timezone
R=Path('F:/Programs/Eye_gaze/Eye_gaze_v0.9.499')
def write(name,s):
    p=R/name;assert not p.exists(),p
    if p.suffix=='.py':ast.parse(s)
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf-8')
def change(s,a,b,n=1):
    assert s.count(a)==n,(a,s.count(a));return s.replace(a,b)

s=(R/'train_full_hybrid_context_warm.py').read_text(encoding='utf-8')
s=change(s,'full_real_hybrid_E_context_warm','full_real_hybrid_F_time')
s=change(s,"CACHE=R/'data/full_hybrid_context_warm'","CACHE=R/'data/full_hybrid_context_warm_time'")
s=change(s,'full_hybrid_context_warm_status','full_hybrid_F_time_status')
s=change(s,"nn.init.zeros_(self.readout[-1].weight);nn.init.zeros_(self.readout[-1].bias)","nn.init.zeros_(self.readout[-1].weight);nn.init.zeros_(self.readout[-1].bias)\n        self.time_current=nn.Linear(2,32,bias=False)\n        nn.init.zeros_(self.time_current.weight)")
s=change(s,'return self.current(packets).tanh()*.25','return F.linear(packets,torch.cat([self.current.weight,self.time_current.weight],1)).tanh()*.25')
s=change(s,'def packet_features(raw,center,radius):','def packet_features(raw,center,radius,anchor_timestamp_us):')
s=change(s,'return f.astype(np.float16)','return np.concatenate([f,packet_timing(raw,anchor_timestamp_us)],1).astype(np.float16)')
timing='''
def packet_timing(raw,anchor_timestamp_us):
    """True raw-N16 endpoint age and inter-endpoint gap; microsecond clock.
    First gap starts at the CNN anchor image timestamp. Subsequent gaps span
    between packet ends, including silent intervals; never just intra-packet dt.
    Every window starts a fresh CNN anchor, while its raw N phase is preserved.
    """
    assert len(raw)%N==0
    ends=raw['t'].astype(np.int64).reshape(-1,N)[:,-1]
    gaps=np.diff(np.concatenate([np.asarray([anchor_timestamp_us],np.int64),ends]))
    assert np.all(gaps>=0) and np.all(ends>=anchor_timestamp_us)
    return np.stack([(ends-anchor_timestamp_us)/160000.,np.log1p(gaps)/10.],1).astype(np.float32)

'''
s=change(s,'@torch.inference_mode()\ndef image_outputs',timing+'\n@torch.inference_mode()\ndef image_outputs')
s=change(s,'shape=(expected,16)','shape=(expected,18)')
s=change(s,'f=packet_features(raw,cc[a],radius[a])','f=packet_features(raw,cc[a],radius[a],d[\'timestamp_us\'][a])')
s=change(s,"raw_n=N,refresh_images=STRIDE,anchor_sha256=sha","raw_n=N,refresh_images=STRIDE,timing_features='raw endpoint age/160ms and log1p inter-endpoint gap_us/10',anchor_sha256=sha")
s=change(s,"save(OUT/'protocol.json',dict(phase=","save(OUT/'protocol.json',dict(seed=3407,extra_parameters=64,initialization='Same baseline E current and readout; added temporal weights zero',phase=")
s=s.replace('E/2 full-recording N16 SNN after full warm-context comparison; same sphere calibration/architecture/seed','F full-recording N16 time-conditioned signed IF; same E CNN/sphere/seed3407')
s=s.replace('current16->32 tanh','current18->32 tanh (16 event statistics + 2 physical-time features)')
s=s.replace('SNN_current_MAC_per_rawN16=512','SNN_current_MAC_per_rawN16=576')
s=s.replace("primary='sphere mapped teacher pupil-reference degrees; compare complete context D with complete C on identical support'","primary='sphere mapped teacher pupil-reference degrees; compare F timing with E on identical support'")
s=s.replace("next='compare frozen A and trained C under identical map on all VAL; do not reopen TEST'","next='whole VAL aligned-gate replay against E same CNN/gate/support; TEST sealed'")
s=change(s,'x=torch.randn(37,16)','x=torch.randn(37,18)')
write('train_full_hybrid_time.py',s)

s=(R/'replay_quality_aligned_warm.py').read_text(encoding='utf-8')
s=change(s,'import train_full_hybrid_context_warm as hy','import train_full_hybrid_time as hy')
s=change(s,"OUT=R/f'experiments/full_quality_E_aligned_{MODE}_replay'","OUT=R/f'experiments/full_quality_F_time_{MODE}_replay'")
s=change(s,'full_quality_E_aligned_{MODE}_replay_status.json','full_quality_F_time_{MODE}_replay_status.json')
s=change(s,'hy.packet_features(raw,centers[a],radii[a])',"hy.packet_features(raw,centers[a],radii[a],d['timestamp_us'][a])")
s=change(s,'packets*512','packets*576')
s=s.replace('same full E sphere SNN','full F time-conditioned sphere SNN')
write('replay_quality_time.py',s)

builder='''"""Build ALL TRAIN/VAL physical-time features on CPU from exact raw packets."""
from pathlib import Path
from datetime import datetime,timezone
import json,os,shutil,hashlib,time
import train_full_hybrid_time as hy
import train_full_hybrid_context_warm as base
from prepare_full_training import read,save,stop,DT
import numpy as np
R=Path(__file__).resolve().parent
def main():
    inv=read(R/'experiments/full_training_inventory.json');total=0;rows=[]
    sha=hashlib.sha256((base.A/'best.pt').read_bytes()).hexdigest();t=time.perf_counter()
    for entry in inv['entries']:
        if not any(k in entry['role_counts'] for k in ('train','validation')):continue
        stop();name=f"user{entry['user']}_eye{entry['eye']}";src=base.CACHE/name;dest=hy.CACHE/name;dest.mkdir(parents=True,exist_ok=True)
        m=read(src/'complete.json');assert m['full_recording'] and m['anchor_sha256']==sha
        if (dest/'complete.json').exists():
            done=read(dest/'complete.json');assert done['anchor_sha256']==sha and done['feature_dimension']==18;rows.append(done);continue
        p=np.load(src/'packets.npy',mmap_mode='r');features=np.lib.format.open_memmap(dest/'packets.npy',mode='w+',dtype=np.float16,shape=(len(p),18))
        with np.load(entry['index']) as z:d=dict(z)
        with np.load(src/'queries.npz') as z:windows=z['windows']
        ev=np.memmap(entry['raw_event_file'],mode='r',dtype=DT,shape=(entry['raw_events'],));counts=d['packet_count_since_reset'];cursor=0;wi=0
        for first,end,rs,re,n,tail in d['packet_ranges']:
            if d['subject_role'][first] not in ('train','validation'):continue
            for a in range(int(first),int(end)-1,4):
                stop();b=min(a+4,int(end)-1);p0=int(counts[a]);number=int(counts[b])-p0
                if number<=0:continue
                assert np.array_equal(windows[wi],np.asarray([cursor,cursor+number,a,b]));raw=ev[int(rs)+p0*16:int(rs)+(p0+number)*16]
                features[cursor:cursor+number,:16]=p[cursor:cursor+number]
                features[cursor:cursor+number,16:]=hy.packet_timing(raw,d['timestamp_us'][a])
                cursor+=number;wi+=1
        assert cursor==len(p)==m['packets'] and wi==len(windows)
        features.flush();del features,p,ev
        shutil.copyfile(src/'queries.npz',dest/'queries.npz')
        m.update(path=str(dest),feature_dimension=18,timing_features='raw endpoint age/160ms; log1p inter-endpoint gap_us/10',base_cache=str(src),queries_sha256=hashlib.sha256((dest/'queries.npz').read_bytes()).hexdigest())
        save(dest/'complete.json',m);rows.append(m);total+=cursor
        save(R/'experiments/full_time_cache_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage='building_full_CPU_timing',streams=len(rows),user=entry['user'],eye=entry['eye'],packets=cursor))
        print(json.dumps(dict(stream=name,packets=cursor,streams=len(rows))),flush=True)
    assert len(rows)==44 and sum(x['packets'] for x in rows if x['role']=='train')==26931524
    save(R/'experiments/full_time_cache_inventory.json',dict(entries=rows,full_streams=44,train_packets=26931524,test_opened=False,seconds=time.perf_counter()-t))
    save(R/'experiments/full_time_cache_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage='complete',streams=44,seconds=time.perf_counter()-t))
if __name__=='__main__':main()
'''
write('prepare_full_time_cache.py',builder)

check='''"""CPU tests for initialization equivalence, streaming and actual-clock inputs."""
from pathlib import Path
import torch,numpy as np,json
import train_full_hybrid_context_warm as base
import train_full_hybrid_time as hy
from prepare_full_training import DT,read,save
R=Path(__file__).resolve().parent
def main():
    torch.set_num_threads(1);torch.manual_seed(3407);old=base.PacketIF();torch.manual_seed(3407);new=hy.PacketIF()
    for k,v in old.state_dict().items():torch.testing.assert_close(v,new.state_dict()[k],rtol=0,atol=0)
    assert not new.time_current.weight.any()
    torch.nn.init.normal_(old.readout[-1].weight,std=.03);new.readout.load_state_dict(old.readout.state_dict())
    # Real full TRAIN stream timing, with each packet's original geometry retained.
    entry=next(e for e in read(R/'experiments/full_training_inventory.json')['entries'] if e['user']==10 and e['eye']==0)
    with np.load(entry['index']) as z:d=dict(z)
    row=next(r for r in d['packet_ranges'] if d['subject_role'][r[0]]=='train' and r[4]>=40)
    a=int(row[0]);p0=int(d['packet_count_since_reset'][a]);ev=np.memmap(entry['raw_event_file'],dtype=DT,mode='r',shape=(entry['raw_events'],));raw=ev[int(row[2])+p0*16:int(row[2])+(p0+40)*16]
    t=hy.packet_timing(raw,d['timestamp_us'][a]);ends=raw['t'].astype(np.int64).reshape(-1,16)[:,-1]
    assert np.allclose(t[:,0],(ends-d['timestamp_us'][a])/160000.)
    x=torch.randn(40,16);xt=torch.cat([x,torch.from_numpy(t)],1);st=torch.tensor([0,0,20]);en=torch.tensor([12,20,40]);ctx=torch.randn(3,16);age=torch.rand(3)
    d0,h0=old.endpoint(x,st,en,ctx,age);d1,h1=new.endpoint(xt,st,en,ctx,age)
    torch.testing.assert_close(d0,d1);torch.testing.assert_close(h0,h1)
    d1.square().mean().backward();assert new.time_current.weight.grad is not None and new.time_current.weight.grad.abs().sum()>0
    # A trained temporal weight can change the response to different ordering
    # of the same event vectors assigned to the same physical packet-end times.
    torch.nn.init.normal_(new.time_current.weight,std=.3)
    q=new.charges(xt);rev=xt.clone();rev[:,:16]=rev.flip(0)[:,:16]
    assert not torch.allclose(q.sum(0),new.charges(rev).sum(0))
    got,hh=new.endpoint(xt,st,en,ctx,age);manual=[]
    for a,b in zip(st,en):
        mem=torch.zeros(32);spikes=torch.zeros(32)
        for charge in q[a:b].detach():
            emitted=torch.floor(mem+charge+.5);mem=mem+charge-emitted;spikes+=emitted
        manual.append(spikes)
    torch.testing.assert_close(hh,torch.stack(manual),rtol=0,atol=0)
    future=xt.clone();future[12:]=torch.randn_like(future[12:])*20
    changed,_=new.endpoint(future,st,en,ctx,age);torch.testing.assert_close(got[0],changed[0],rtol=0,atol=0)
    zero,_=new.endpoint(xt,st,en,ctx,age,ablate=True);assert not zero.any()
    hy.OUT.mkdir(parents=True,exist_ok=True);hy.check()
    save(R/'experiments/full_time_preflight.json',dict(passed=True,real_train_user=10,raw_N=16,extra_parameters=64,current_MAC=576,checks=['baseline initialization preserved','added temporal gradient nonzero','actual endpoint clock and silence gaps','event-order sensitivity when temporal weights learned','exact signed IF streaming','future cannot affect earlier query','no events exact hold','full-stream packet partition'],test_opened=False))
    print('PASS time-conditioned IF preflight',flush=True)
if __name__=='__main__':main()
'''
write('check_time_conditioned.py',check)

summary='''"""Whole-data E vs time-conditioned F, fixed aligned gate and CNN."""
from pathlib import Path
import json,numpy as np
from datetime import datetime,timezone
R=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def main():
    result={}
    for key,train,replay in [('E','full_real_hybrid_E_context_warm','full_quality_E_aligned_best_replay'),('F','full_real_hybrid_F_time','full_quality_F_time_best_replay')]:
        tr=read(R/f'experiments/{train}/complete.json');rp=read(R/f'experiments/{replay}/complete.json');hist=read(R/f'experiments/{train}/history.json')
        assert all(x['packets_seen']==26931524 and x['queries_seen']==236047 for x in hist)
        val=min(hist,key=lambda x:x['best_deg'])['validation']
        result[key]=dict(epochs=tr['epochs'],offline_reference_deg=tr['best_deg'],closed_loop_reference_deg=rp['subject_macro_reference_deg'],nominal_deg=float(np.mean([u['nominal_deg'] for u in rp['per_user']])),coverage=rp['subject_macro_valid_coverage'],invalid_outputs=sum(x['invalid_outputs'] for x in rp['rows']),logical_MAC=rp['logical_counted_MAC'],training_seconds=tr['seconds'],high_motion_proxy_macro_deg=float(np.mean([u['high_motion_proxy_deg'] for u in val['per_user']])),per_user=rp['per_user'])
    for u in [2,21,22,23]:
        for eye in [0,1]:
            with np.load(R/f'experiments/full_quality_E_aligned_best_replay/user{u}_eye{eye}.npz') as a,np.load(R/f'experiments/full_quality_F_time_best_replay/user{u}_eye{eye}.npz') as b:
                for k in ['frame_index','timestamp_us','role','quality_true','quality_predicted']:assert np.array_equal(a[k],b[k])
                assert np.array_equal(np.isfinite(a['error_reference_deg']),np.isfinite(b['error_reference_deg']))
    report=dict(utc=datetime.now(timezone.utc).isoformat(),variants=result,reference_change_deg=result['F']['closed_loop_reference_deg']-result['E']['closed_loop_reference_deg'],nominal_change_deg=result['F']['nominal_deg']-result['E']['nominal_deg'],MAC_increase_percent=100*(result['F']['logical_MAC']/result['E']['logical_MAC']-1),test_opened=False,scope='Full assigned TRAIN and whole VAL, same E CNN and aligned gate, same support. Timing-conditioned IF is not a leaky-neuron model. Shared-GPU training seconds are wall time, MAC excludes nonlinear/data movement.')
    (R/'experiments/full_time_pipeline/comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
'''
write('summarize_full_time.py',summary)

s=(R/'run_full_CE_seed4307_pipeline.py').read_text(encoding='utf-8')
s=s.replace('full_CE_seed4307_pipeline','full_time_pipeline')
start=s.index('    tasks=[');end=s.index("    save(OUT/'complete.json'",start)
s=s[:start]+'''    while not (R/'experiments/full_CE_seed4307_pipeline/complete.json').exists():
        stop();prior_path=R/'experiments/full_CE_seed4307_pipeline_status.json'
        prior=json.loads(prior_path.read_text()) if prior_path.exists() else {}
        if prior.get('stage') in ('failed','stopped'):raise RuntimeError(f'Prior pair needs recovery: {prior}')
        status('waiting_full_seed_pair_no_CUDA',prior_phase=prior.get('phase'));time.sleep(30)
    assert (R/'experiments/full_time_cache_inventory.json').exists()
    assert json.loads((R/'experiments/full_time_preflight.json').read_text())['passed']
    run('F_full_SNN','train_full_hybrid_time.py',R/'experiments/full_real_hybrid_F_time/complete.json')
    run('F_full_VAL','replay_quality_time.py',R/'experiments/full_quality_F_time_best_replay/complete.json')
    run('comparison','summarize_full_time.py',OUT/'comparison.json',gpu=False)
'''+s[end:]
s=s.replace('Full C/E SNN second-seed convergence and whole-VAL replays, serial.','Full time-conditioned IF experiment, after the active matched-seed pair.')
write('run_full_time_pipeline.py',s)
plan=dict(utc=datetime.now(timezone.utc).isoformat(),hypothesis='Same packet-statistic set loses chronology in endpoint sum. Actual packet time and gaps condition nonlinear currents to retain timing without serial LIF computation.',method='16 base event statistics + actual packet endpoint age since CNN anchor /160ms + log1p inter-endpoint gap_us /10 -> 32 bipolar IF; exact same CNN/readout/seed3407; temporal weights initialized zero',difference_from_prior='Not repeated recent64 branch, not a leaky IF claim. Preserves all rawN16 packets, adds 64 weights and 64 MAC/packet; readout unchanged.',full_train_packets_per_epoch=26931524,queries_per_epoch=236047,train_users=18,val_users=4,epoch_cap=None,patience=5,halvings=5,continue_after_fifth=True,wait_for='full_CE_seed4307_pipeline complete',test_opened=False)
write('experiments/full_time_plan.json',json.dumps(plan,indent=2))
print('Prepared time-conditioned full training and cache builder')

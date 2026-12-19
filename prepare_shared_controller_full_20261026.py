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
core='''"""One causal CNN owner for quality ROI and gaze; invalid -> global reacquisition.

CNN outputs may be precomputed for research replay, but the clock exposes only
strictly past requested frames. Every actual scheduled refresh is counted,
including terminal refreshes without a later prediction. No teacher input.
"""
from pathlib import Path
from datetime import datetime,timezone
import os,time,hashlib,json,msvcrt
import train_full_hybrid_context_warm as hy
import train_full_quality_local as q
from context_model import Anchor
from prepare_full_training import read,save,stop,packet_index,DT
import numpy as np,torch,cv2
R=Path(__file__).resolve().parent
IMAGES=R/'data/shared_owner_CNN_E'
INITIAL=R/'data/full_quality_H_shared_initial'
BEST=R/'data/full_quality_H_shared_best_VAL'
ANCHOR=hy.A/'best.pt'
SOURCE=R/'experiments/full_quality_gate_E_aligned/best.pt'
GATE_OUT=R/'experiments/full_quality_gate_H_shared'

class SharedAnchorClock:
    def __init__(self):
        self.anchor=-1;self.last_i=-1;self.last_t=None;self.last_role=None;self.allowed=False
    def before(self,i,t,role,readable):
        if self.last_t is None or i!=self.last_i+1 or role!=self.last_role or t-self.last_t>80000:self.anchor=-1
        self.allowed=bool(readable and role in ('train','validation'))
        if not self.allowed:self.anchor=-1
        self.last_i=i;self.last_t=int(t);self.last_role=role
        assert self.anchor<i
        return self.anchor
    def after(self,i,quality):
        assert i==self.last_i
        if not self.allowed or quality!=0:
            self.anchor=-1;return False
        if self.anchor<0 or i-self.anchor>=4:
            self.anchor=i;return True
        return False

def image_cache(entry,cnn=None,ck=None):
    dest=IMAGES/f"user{entry['user']}_eye{entry['eye']}";dest.mkdir(parents=True,exist_ok=True)
    sha=hashlib.sha256(ANCHOR.read_bytes()).hexdigest()
    if not (dest/'complete.json').exists():
        assert cnn is not None and ck is not None
        o=hy.image_outputs(cnn,entry,ck)
        np.savez(dest/'outputs.npz',center=o[0],context=o[1],radius=o[2],quality=o[3])
        save(dest/'complete.json',dict(anchor_sha256=sha,user=entry['user'],eye=entry['eye'],frames=len(o[0]),test_opened=False))
    assert read(dest/'complete.json')['anchor_sha256']==sha
    with np.load(dest/'outputs.npz') as z:return tuple(z[k] for k in ['center','context','radius','quality'])

@torch.inference_mode()
def build_rollout(entries,destroot,gate_checkpoint,status):
    """Batch independent eyes at the same frame index, never batch future time."""
    destroot.mkdir(parents=True,exist_ok=True)
    gate_sha=hashlib.sha256(gate_checkpoint.read_bytes()).hexdigest();anchor_sha=hashlib.sha256(ANCHOR.read_bytes()).hexdigest()
    torch.set_num_threads(2);cv2.setNumThreads(1)
    ck=torch.load(ANCHOR,map_location='cpu',weights_only=False);cnn=Anchor().cuda().eval();cnn.load_state_dict(ck['model'])
    gate=q.Gate().cuda().eval();gate.load_state_dict(torch.load(gate_checkpoint,map_location='cuda',weights_only=False)['model'])
    streams=[];completed=[]
    for entry in entries:
        stop();dest=destroot/f"user{entry['user']}_eye{entry['eye']}";dest.mkdir(parents=True,exist_ok=True)
        if (dest/'complete.json').exists():
            m=read(dest/'complete.json');assert m['anchor_sha256']==anchor_sha and m['rollout_gate_sha256']==gate_sha;completed.append(m);continue
        status('precompute_CNN_for_causal_replay',user=entry['user'],eye=entry['eye'],completed=len(completed)+len(streams))
        centers,_,radii,_=image_cache(entry,cnn,ck)
        with np.load(entry['index']) as z:d={k:z[k] for k in ['index','subject_role','timestamp_us']};readable=z['source_readable'] if 'source_readable' in z.files else np.ones(len(z['index']),bool)
        selected=np.flatnonzero(np.isin(d['subject_role'],['train','validation'])&readable)
        n=len(d['index']);lookup=np.full(n,-1,np.int64);lookup[selected]=np.arange(len(selected))
        views=np.lib.format.open_memmap(dest/'views.npy',mode='w+',dtype=np.uint8,shape=(len(selected),2,32,48))
        streams.append(dict(entry=entry,dest=dest,d=d,readable=readable,sel=selected,lookup=lookup,views=views,native=np.load(entry['native_images'],mmap_mode='r'),centers=centers,radii=radii,clock=SharedAnchorClock(),past=np.full(n,-1,np.int64),quality=np.full(n,2,np.int8),refresh=[],fallback=0))
    del cnn,ck;torch.cuda.empty_cache();started=time.perf_counter()
    for i in range(max([len(s['d']['index']) for s in streams],default=0)):
        stop();batch=[];active=[]
        for s in streams:
            if i>=len(s['d']['index']):continue
            j=s['clock'].before(i,int(s['d']['timestamp_us'][i]),str(s['d']['subject_role'][i]),bool(s['readable'][i]));k=int(s['lookup'][i]);s['past'][i]=j
            if k<0:s['clock'].after(i,2);continue
            im=s['native'][i];whole=cv2.resize(im,(48,32),interpolation=cv2.INTER_AREA)
            if j>=0:
                assert j<i and np.isfinite(s['centers'][j]).all() and np.isfinite(s['radii'][j]).all()
                local=q.crop(im,s['centers'][j],s['radii'][j])
            else:local=whole;s['fallback']+=1
            v=np.stack([whole,local]);s['views'][k]=v;batch.append(v);active.append(s)
        if batch:
            x=torch.from_numpy(np.stack(batch)).cuda().float()/255;pred=gate(x)[0].argmax(1).cpu().numpy()
            for s,quality in zip(active,pred):
                s['quality'][i]=int(quality)
                if s['clock'].after(i,int(quality)):s['refresh'].append(i)
        if i%200==0:status('causal_quality_rollout',frame=i,max_frames=max(len(s['d']['index']) for s in streams),streams=len(streams),seconds=time.perf_counter()-started)
    for s in streams:
        s['views'].flush();np.save(s['dest']/'frame_ids.npy',s['sel'],allow_pickle=False)
        np.save(s['dest']/'past_anchor_ids.npy',s['past'][s['sel']],allow_pickle=False)
        np.save(s['dest']/'quality_predicted.npy',s['quality'],allow_pickle=False)
        np.save(s['dest']/'cnn_refresh_indices.npy',np.asarray(s['refresh'],np.int64),allow_pickle=False)
        assert np.all(s['past'][s['sel']]<s['sel'])
        m=dict(user=s['entry']['user'],eye=s['entry']['eye'],frames=len(s['sel']),full_recording=True,anchor_sha256=anchor_sha,rollout_gate_sha256=gate_sha,cnn_refresh_indices=len(s['refresh']),fallback_global_frames=s['fallback'],crop_geometry='shared strictly-past gaze CNN anchor; predicted invalid resets ROI to global view; current CNN refresh occurs only after classification',cache=str(s['dest']),test_opened=False)
        save(s['dest']/'complete.json',m);completed.append(m)
    del streams,gate;torch.cuda.empty_cache()
    return completed

def check():
    # Schedules use metadata and predicted quality only. Teacher labels/geometry
    # are not arguments, and non-target roles never trigger a CNN refresh.
    t=np.arange(36,dtype=np.int64)*40000;roles=np.full(36,'train',dtype='U16');roles[28:]='validation';t[20:]+=100001
    valid=np.ones(36,bool);valid[17]=False;quality=np.zeros(36,np.int64);quality[6:10]=1;quality[14]=2;quality[17]=2;quality[24]=1
    def run(qs):
        clock=SharedAnchorClock();past=[];refresh=[]
        for i in range(len(t)):
            past.append(clock.before(i,int(t[i]),str(roles[i]),bool(valid[i])))
            if clock.after(i,int(qs[i])):refresh.append(i)
        return np.asarray(past),np.asarray(refresh)
    past,refresh=run(quality);assert np.all(past<np.arange(len(t)))
    assert past[7]==past[10]==past[15]==past[18]==past[20]==past[25]==past[28]==-1
    assert not np.intersect1d(refresh,np.flatnonzero((quality!=0)|~valid)).size
    changed=quality.copy();changed[18:]=1;assert np.array_equal(run(changed)[0][:19],past[:19])
    events=np.arange(0,int(t[-1])+10000,997,dtype=np.int64)
    plan=packet_index(t,events,(quality==0)&valid,roles,n=16)
    counts=plan['packet_count_since_reset'];needed=[]
    for first,end,rs,re,total,tail in plan['packet_ranges']:
        for a in range(int(first),int(end)-1,4):
            b=min(a+4,int(end)-1)
            if counts[b]<=counts[a]:continue
            needed.append(a)
            for i in range(a+1,b+1):
                if counts[i]>counts[a]:assert past[i]==a,(i,past[i],a)
    assert set(needed)<=set(refresh.tolist())
    # Real TRAIN image passes whole/local fallback, gradients and finite shapes.
    entry=next(e for e in read(R/'experiments/full_training_inventory.json')['entries'] if e['user']==10 and e['eye']==0)
    image=np.load(entry['native_images'],mmap_mode='r')[100]
    whole=cv2.resize(image,(48,32));local=q.crop(image,np.array([173.,130.]),np.array([15.,15.]))
    model=q.Gate();logits,area=model(torch.from_numpy(np.stack([[whole,local],[whole,whole]])).float()/255)
    (logits.square().mean()+area.mean()).backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    save(R/'experiments/full_shared_owner_preflight.json',dict(passed=True,checks=['strict past before current classification','invalid or gap/role reset to global','quality-only no teacher inputs','no CNN refresh on rejected/unreadable','future predictions cannot change past','rawN16/gaze refresh anchors match shared clock','real TRAIN crop/fallback finite backward'],sample_performance_claim=False,test_opened=False))
    print('PASS shared causal CNN owner, NaN/reset anchor schedule, full-input routing checks',flush=True)

def main():
    if '--check' in __import__('sys').argv:return check()
    mode=os.environ.get('SHARED_OWNER_MODE','initial');assert mode in ['initial','best']
    root=INITIAL if mode=='initial' else BEST;checkpoint=SOURCE if mode=='initial' else GATE_OUT/'best.pt'
    out=R/f'experiments/full_shared_owner_{mode}_rollout';out.mkdir(parents=True,exist_ok=True)
    lock=(out/'rollout.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    if (out/'complete.json').exists():return
    torch.cuda.set_per_process_memory_fraction(.4)
    def status(stage,**kw):save(R/f'experiments/full_shared_owner_{mode}_rollout_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,**kw))
    report=read(R/'experiments/full_training_inventory.json');entries=[e for e in report['entries'] if any(k in e['role_counts'] for k in ('train','validation')) and (mode=='initial' or 'validation' in e['role_counts'])]
    started=time.perf_counter();rows=build_rollout(entries,root,checkpoint,status)
    assert len(rows)==(44 if mode=='initial' else 8)
    expected=303632 if mode=='initial' else 41969;assert sum(r['frames'] for r in rows)==expected
    save(out/'complete.json',dict(entries=rows,frames=expected,seconds=time.perf_counter()-started,mode=mode,full_assigned_data=True,test_opened=False));status('complete',streams=len(rows),frames=expected)
if __name__=='__main__':main()
'''
write('shared_anchor_controller.py',core)

s=(R/'train_full_quality_aligned_warm.py').read_text(encoding='utf-8')
s=change(s,'full_quality_gate_E_aligned','full_quality_gate_H_shared')
s=change(s,'data/full_quality_E_aligned','data/full_quality_H_shared_initial')
s=change(s,'full_quality_E_aligned_status','full_quality_H_shared_status')
s=s.replace("SOURCE=R/'experiments/full_quality_gate_C_local/best.pt'","SOURCE=R/'experiments/full_quality_gate_E_aligned/best.pt'")
old='q.OUT=OUT;q.CACHE=CACHE;q.ANCHOR=ANCHOR;q.Anchor=Anchor;q.status=status'
new='''q.OUT=OUT;q.CACHE=CACHE;q.ANCHOR=ANCHOR;q.Anchor=Anchor;q.status=status
    def existing_controller_cache(entry,cnn,ck,sha):
        dest=CACHE/f"user{entry['user']}_eye{entry['eye']}"
        meta=read(dest/'complete.json');assert meta['anchor_sha256']==sha and meta['full_recording']
        assert meta['rollout_gate_sha256']==hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        return meta
    q.make_cache=existing_controller_cache'''
s=change(s,old,new)
s=s.replace('fine-tune all weights on new strictly-past selected warm CNN crops','fine-tune all weights on shared-owner causal rollout crops from frozen initial gate')
s=s.replace('past stride4 anchor, role/gap reset; no teacher geometry or future input','shared last gaze CNN anchor; predicted invalid resets to whole-eye fallback; policy generated by initial gate, no teacher input')
s=s.replace('whole VAL old-gate/new-ROI vs adapted-gate/new-ROI, same frozen full E SNN, NaN/reset/N16 wait and counted actual shared anchors','fresh closed-loop shared-owner whole VAL initial/adapted gates, same E SNN; actual refreshes including unused terminal calls; reset and N16 wait')
s=s.replace("action='initial_C_on_new_ROI'","action='initial_gate_on_shared_owner_rollout'")
s=s.replace('whole VAL initial/adapted gate replays with same E CNN+SNN','fresh closed-loop initial/adapted controller VAL with same E CNN+SNN')
write('train_full_quality_shared_owner.py',s)

s=(R/'replay_quality_aligned_warm.py').read_text(encoding='utf-8')
s=change(s,'from train_full_quality_aligned_warm import Gate,CACHE as QCACHE,OUT as QOUT,ANCHOR as GATE_ANCHOR','from train_full_quality_shared_owner import Gate,OUT as QOUT,ANCHOR as GATE_ANCHOR\nimport shared_anchor_controller as controller')
s=change(s,"OUT=R/f'experiments/full_quality_E_aligned_{MODE}_replay'","OUT=R/f'experiments/full_quality_H_shared_{MODE}_replay'\nQCACHE=controller.INITIAL if MODE=='initial' else controller.BEST")
s=change(s,'full_quality_E_aligned_{MODE}_replay_status.json','full_quality_H_shared_{MODE}_replay_status.json')
start=s.index("    ids=np.load(dest/'frame_ids.npy');images=");end=s.index("    ev=np.memmap(entry['raw_event_file']",start)
s=s[:start]+'''    ids=np.load(dest/'frame_ids.npy');past=np.load(dest/'past_anchor_ids.npy')
    quality=np.load(dest/'quality_predicted.npy');refresh=np.load(dest/'cnn_refresh_indices.npy')
    expected_gate=controller.SOURCE if MODE=='initial' else QOUT/'best.pt'
    assert read(dest/'complete.json')['rollout_gate_sha256']==__import__('hashlib').sha256(expected_gate.read_bytes()).hexdigest()
    centers,contexts,radii,_=controller.image_cache(entry)
    past_full=np.full(n,-1,np.int64);past_full[ids]=past
''' + s[end:]
s=change(s,'if q>0:\n                    starts.append',"if q>0:\n                    assert past_full[i]==a, (i,int(past_full[i]),a)\n                    starts.append")
old='gate_calls=set(int(i) for i in past if i>=0);gaze_calls=set(gaze_calls);union=gate_calls|gaze_calls'
new='''gate_calls=set(int(i) for i in past if i>=0);gaze_calls=set(gaze_calls);union=set(refresh.tolist())
    assert gate_calls<=union and gaze_calls<=union
    assert np.all(quality[refresh]==0) and np.all(role[refresh]&readable[refresh])'''
s=change(s,old,new)
s=change(s,'shared_CNN_calls=len(gate_calls&gaze_calls),unique_CNN_calls=len(union)','shared_CNN_calls=len(gate_calls&gaze_calls),terminal_or_unused_CNN_calls=len(union-(gate_calls|gaze_calls)),unique_CNN_calls=len(union)')
s=change(s,'common=common)','common=common,past_anchor_indices=past_full,cnn_refresh_indices=refresh)')
s=s.replace('C gate on selected warm E CNN strictly-past crops','gate with one causal shared CNN owner and whole-eye fallback after predicted invalid')
s=s.replace('includes two-view quality gate and union of exact same warm CNN crop/gaze frame requests; shared calls counted once','includes two-view quality gate and every actual causal shared-owner CNN refresh, including terminal calls without a future output')
write('replay_quality_shared_owner.py',s)

summary='''"""Full shared-owner trained gate/controller result, no TEST input."""
from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
R=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def main():
    dirs={'E_separate_clocks':'full_quality_E_aligned_best_replay','H_initial':'full_quality_H_shared_initial_replay','H_adapted':'full_quality_H_shared_best_replay'};result={};common={}
    for name,d in dirs.items():
        r=read(R/f'experiments/{d}/complete.json');tot=lambda k:sum(x[k] for x in r['rows'])
        result[name]=dict(reference_deg=r['subject_macro_reference_deg'],nominal_deg=float(np.mean([u['nominal_deg'] for u in r['per_user']])),coverage=r['subject_macro_valid_coverage'],scored=tot('scored'),invalid_outputs=tot('invalid_outputs'),invalid_frames=tot('invalid_frames'),blink_output_rate=tot('blink_outputs')/tot('blink_frames'),unknown_output_rate=tot('unknown_outputs')/tot('unknown_frames'),MAC=r['logical_counted_MAC'],CNN_calls=tot('unique_CNN_calls'),recovery_failed_runs=sum(u['recovery_failed_runs'] for u in r['per_user']),per_user=r['per_user'])
    for variant in ['H_initial','H_adapted']:
        rows=[]
        for u in [2,21,22,23]:
            e=[];h=[]
            for eye in [0,1]:
                with np.load(R/f"experiments/{dirs['E_separate_clocks']}/user{u}_eye{eye}.npz") as a,np.load(R/f'experiments/{dirs[variant]}/user{u}_eye{eye}.npz') as b:
                    for k in ['frame_index','timestamp_us','role','quality_true']:assert np.array_equal(a[k],b[k])
                    keep=np.isfinite(a['error_reference_deg'])&np.isfinite(b['error_reference_deg']);e.extend(a['error_reference_deg'][keep]);h.extend(b['error_reference_deg'][keep])
            rows.append(dict(user=u,common_frames=len(e),E_reference_deg=float(np.mean(e)),H_reference_deg=float(np.mean(h))))
        common[variant]=rows
        result[variant]['MAC_change_percent']=100*(result[variant]['MAC']/result['E_separate_clocks']['MAC']-1)
    report=dict(utc=datetime.now(timezone.utc).isoformat(),variants=result,common_support=common,full_gate_training=read(R/'experiments/full_quality_gate_H_shared/complete.json'),test_opened=False,scope='All TRAIN261663 frames in gate fitting; fresh causal full8stream VAL for initial and adapted controllers. E CNN/SNN seed3407 fixed. Offline image precomputation is replay acceleration only; logical budget counts all actual shared-controller refreshes including unused terminal calls. Baseline E used consumed call union, so cost comparison is conservative for H. Evaluate reference/nominal angle together with coverage, invalid outputs and recovery; no automatic adoption.')
    (R/'experiments/full_shared_owner_pipeline/comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({k:{x:v[x] for x in ['reference_deg','nominal_deg','coverage','invalid_outputs','MAC','CNN_calls']} for k,v in result.items()}),flush=True)
if __name__=='__main__':main()
'''
write('summarize_shared_owner.py',summary)

s=(R/'run_full_half_pipeline.py').read_text(encoding='utf-8');s=s.replace('full_half_pipeline','full_shared_owner_pipeline')
s=s.replace('Full half-width IF experiment alongside the independent matched-seed pair.','Full shared-owner rollout, all-frame gate adaptation, and fresh closed-loop VAL.')
s=change(s,'def run(phase,script,done,gpu=True):','def run(phase,script,done,gpu=True,mode=None):')
s=change(s,"stop();env=os.environ.copy();env['ALIGNED_GATE_MODE']='best'","stop();env=os.environ.copy();env['ALIGNED_GATE_MODE']=mode or 'best';env['SHARED_OWNER_MODE']=mode or 'initial'")
start=s.index("    assert (R/'data/full_hybrid_context_warm').exists()");end=s.index("    save(OUT/'complete.json'",start)
s=s[:start]+'''    assert json.loads((R/'experiments/full_shared_owner_preflight.json').read_text())['passed']
    run('initial_full_rollout','shared_anchor_controller.py',R/'experiments/full_shared_owner_initial_rollout/complete.json',mode='initial')
    run('full_gate_training','train_full_quality_shared_owner.py',R/'experiments/full_quality_gate_H_shared/complete.json')
    run('initial_full_VAL','replay_quality_shared_owner.py',R/'experiments/full_quality_H_shared_initial_replay/complete.json',mode='initial')
    run('adapted_full_VAL_rollout','shared_anchor_controller.py',R/'experiments/full_shared_owner_best_rollout/complete.json',mode='best')
    run('adapted_full_VAL','replay_quality_shared_owner.py',R/'experiments/full_quality_H_shared_best_replay/complete.json',mode='best')
    run('comparison','summarize_shared_owner.py',OUT/'comparison.json',gpu=False)
''' +s[end:]
write('run_full_shared_owner_pipeline.py',s)
plan=dict(utc=datetime.now(timezone.utc).isoformat(),hypothesis='Shared CNN weights still incur7805 gate-only refreshes on full VAL due to independent clock phases. One causal owner aligns crop and gaze anchors; predicted invalid drops stale ROI and uses current whole-eye view for reacquisition.',controller='At frame i classify with current pixels cropped using most recent requested CNN from j<i. Rejected/unreadable/role-gap resets anchor. After valid classification schedule CNN at current frame if firstvalid or4images elapsed; image cannot influence its own current gaze. Every scheduled call counted including no-future-output terminal calls.',architecture='Same E jointCNN, E3407 signedIF32 N16, C two-view gate; full gate finetuning on controller-generated TRAIN views',training_frames=261663,VAL_readable_frames=41969,full_TRAIN_VAL_streams=44,initial_rollout_policy='frozen C weights on new causal inputs',validation='Best adapted gate receives fresh feedback-driven VAL rollout, not just cached teacher-policy views',epoch_cap=None,patience=5,halvings=5,continue_after_fifth=True,test_opened=False,all_artifacts_F=True)
write('experiments/full_shared_owner_plan.json',json.dumps(plan,indent=2))
print('Prepared shared-owner full rollout/training/validation pipeline')

"""One CNN owner, tracking versus search states; invalid gaze never disables eye search.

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
INITIAL=R/'data/full_quality_I_search_initial'
BEST=R/'data/full_quality_I_search_best_VAL'
ANCHOR=hy.A/'best.pt'
SOURCE=R/'experiments/full_quality_gate_E_aligned/best.pt'
GATE_OUT=R/'experiments/full_quality_gate_I_search'

class SharedAnchorClock:
    def __init__(self):
        self.anchor=-1;self.tracking=False;self.last_i=-1;self.last_t=None;self.last_role=None;self.allowed=False
    def before(self,i,t,role,readable):
        if self.last_t is None or i!=self.last_i+1 or role!=self.last_role or t-self.last_t>80000:self.anchor=-1;self.tracking=False
        self.allowed=bool(readable and role in ('train','validation'))
        if not self.allowed:self.anchor=-1;self.tracking=False
        self.last_i=i;self.last_t=int(t);self.last_role=role
        assert self.anchor<i
        return self.anchor
    def after(self,i,quality):
        assert i==self.last_i
        if not self.allowed:
            self.anchor=-1;self.tracking=False;return False
        if quality!=0:
            # Gaze/SNN reset is separate from eye search. Refresh only the
            # quality ROI at stride four while rejected; never output gaze.
            self.tracking=False
            if self.anchor<0 or i-self.anchor>=4:
                self.anchor=i;return True
            return False
        # First accepted frame gets its OWN fresh gaze anchor, even if a search
        # CNN was just computed. Raw-N/SNN must not carry across rejection.
        refresh=not self.tracking or self.anchor<0 or i-self.anchor>=4
        self.tracking=True
        if refresh:self.anchor=i
        return refresh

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
        m=dict(user=s['entry']['user'],eye=s['entry']['eye'],frames=len(s['sel']),full_recording=True,anchor_sha256=anchor_sha,rollout_gate_sha256=gate_sha,cnn_refresh_indices=len(s['refresh']),fallback_global_frames=s['fallback'],search_CNN_refreshes=int(np.count_nonzero(s['quality'][np.asarray(s['refresh'],np.int64)]!=0)),crop_geometry='strictly-past shared CNN; rejected state keeps stride4 search ROI only; first accepted frame refreshes new gaze anchor; gap/role/unreadable resets all',cache=str(s['dest']),test_opened=False)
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
    assert past[7]>=0 and past[10]>=0 and past[15]>=0 and past[25]==24
    assert past[18]==past[20]==past[28]==-1
    assert not np.intersect1d(refresh,np.flatnonzero(~valid)).size
    assert np.intersect1d(refresh,np.flatnonzero(quality!=0)).size>0
    for first_valid in [10,15,18,20,25,28]: assert first_valid in refresh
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
    save(R/'experiments/full_search_owner_preflight.json',dict(passed=True,checks=['strict past before current classification','invalid clears tracking but keeps search; gap/role/unreadable clear all','quality-only no teacher inputs','stride4 quality-only search on rejected; no unreadable refresh; acceptance refreshes own anchor','future predictions cannot change past','rawN16/gaze refresh anchors match shared clock','real TRAIN crop/fallback finite backward'],sample_performance_claim=False,test_opened=False))
    print('PASS separate tracking/search states, causal shared CNN, first-valid reacquisition and full rawN16 mapping',flush=True)

def main():
    if '--check' in __import__('sys').argv:return check()
    mode=os.environ.get('SEARCH_OWNER_MODE','initial');assert mode in ['initial','best']
    root=INITIAL if mode=='initial' else BEST;checkpoint=SOURCE if mode=='initial' else GATE_OUT/'best.pt'
    out=R/f'experiments/full_search_owner_{mode}_rollout';out.mkdir(parents=True,exist_ok=True)
    lock=(out/'rollout.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    if (out/'complete.json').exists():return
    torch.cuda.set_per_process_memory_fraction(.4)
    def status(stage,**kw):save(R/f'experiments/full_search_owner_{mode}_rollout_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,**kw))
    report=read(R/'experiments/full_training_inventory.json');entries=[e for e in report['entries'] if any(k in e['role_counts'] for k in ('train','validation')) and (mode=='initial' or 'validation' in e['role_counts'])]
    started=time.perf_counter();rows=build_rollout(entries,root,checkpoint,status)
    assert len(rows)==(44 if mode=='initial' else 8)
    expected=303632 if mode=='initial' else 41969;assert sum(r['frames'] for r in rows)==expected
    save(out/'complete.json',dict(entries=rows,frames=expected,seconds=time.perf_counter()-started,mode=mode,full_assigned_data=True,test_opened=False));status('complete',streams=len(rows),frames=expected)
if __name__=='__main__':main()

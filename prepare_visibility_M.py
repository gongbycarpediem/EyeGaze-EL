"""Encode every TRAIN/VAL frame once with the already fully trained C CNN."""
from pathlib import Path
from datetime import datetime,timezone
import os,hashlib
import numpy as np
import torch
from train_full_quality_local import Gate,OUT as COUT,CACHE
from prepare_full_training import read,save,stop
from temporal_visibility import encode_views,VisibilityHead
R=Path(__file__).resolve().parent;OUT=R/'data/full_visibility_M'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'complete.json').exists():return
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.4)
    ck=torch.load(COUT/'best.pt',map_location='cpu',weights_only=False)
    gate=Gate().cuda().eval();gate.load_state_dict(ck['model'])
    features=np.lib.format.open_memmap(OUT/'features.npy',mode='w+',shape=(303632,68),dtype=np.float32)
    arrays={k:[] for k in ['prev1','prev2','dt1','dt2','label','area','trend','trend_valid','user','eye','validation','frame']}
    cursor=0;rows=[];first=True
    for e in read(R/'experiments/full_training_inventory.json')['entries']:
        if not any(k in e['role_counts'] for k in ['train','validation']):continue
        stop();cache=CACHE/f"user{e['user']}_eye{e['eye']}";ids=np.load(cache/'frame_ids.npy')
        views=np.load(cache/'views.npy',mmap_mode='r')
        with np.load(e['index']) as z:d=dict(z)
        assert d.get('source_readable',np.ones(len(d['index']),bool))[ids].all()
        n=len(ids);p1=np.arange(n);p2=np.arange(n);dt1=np.zeros(n,np.float32);dt2=np.zeros(n,np.float32)
        t=d['timestamp_us'][ids];role=d['subject_role'][ids]
        for i in range(1,n):
            gap=(int(t[i])-int(t[i-1]))/1e6
            if ids[i]==ids[i-1]+1 and role[i]==role[i-1] and 0<gap<=.080001:
                p1[i]=i-1;p2[i]=p1[i-1];dt1[i]=gap;dt2[i]=dt1[i-1]
        assert (p1<=np.arange(n)).all() and (p2<=p1).all() and (role[p1]==role).all()
        with torch.inference_mode():
            for a in range(0,n,1024):
                stop();x=torch.from_numpy(np.array(views[a:a+1024])).cuda().float()/255
                f=encode_views(gate,x);features[cursor+a:cursor+a+len(x)]=f.cpu().numpy()
                if first:
                    head=VisibilityHead().cuda();head.warm_start(ck['model'])
                    old_logits,old_area=gate(x);new_logits,new_area,trend=head(f,f,f,torch.zeros(len(f),device='cuda'),torch.zeros(len(f),device='cuda'))
                    torch.testing.assert_close(new_logits,old_logits,atol=1e-6,rtol=1e-5);torch.testing.assert_close(new_area,old_area);assert not trend.any();first=False
        area=d['area_ratio'][ids].astype(np.float32);known=np.isfinite(area)&np.isfinite(area[p1])&(dt1>0)
        trend=np.zeros(n,np.float32);trend[known]=np.clip((area[known]-area[p1[known]])*.04/dt1[known],-1,1)
        values=dict(prev1=p1+cursor,prev2=p2+cursor,dt1=dt1,dt2=dt2,label=d['quality_label'][ids],area=area,trend=trend,trend_valid=known,
                    user=np.full(n,e['user'],np.int64),eye=np.full(n,e['eye'],np.int64),validation=role=='validation',frame=ids)
        for k,v in values.items():arrays[k].append(v)
        rows.append(dict(user=e['user'],eye=e['eye'],start=cursor,end=cursor+n,frames=n,role='validation' if (role=='validation').any() else 'train'))
        cursor+=n;save(R/'experiments/visibility_M_cache_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage='encoding_full_frames',frames=cursor,streams=len(rows)))
    assert cursor==303632 and len(rows)==44
    features.flush();del features
    data={k:np.concatenate(v) for k,v in arrays.items()};assert (~data['validation']).sum()==261663 and data['validation'].sum()==41969
    np.savez_compressed(OUT/'index.npz',**data)
    meta=dict(entries=rows,TRAIN_frames=261663,VAL_frames=41969,features=68,source_C_checkpoint=str(COUT/'best.pt'),
        source_sha256=hashlib.sha256((COUT/'best.pt').read_bytes()).hexdigest(),encoder='frozen C whole-eye/local CNN, already full-recording trained',
        history='current + previous2 embeddings with measured dt; same eye/role, consecutive readable frames, gap<=80ms; no teacher-visibility resets',
        visibility_history_survives_blink=True,gaze_history_resets_on_rejection=True,
        labels='frozen area-based pseudo-quality, unknown separate; area change auxiliary only where known',
        memory_per_eye_feature_history_bytes=2*68*4,initial_C_gate_parity_verified=True,test_opened=False)
    save(OUT/'complete.json',meta);save(R/'experiments/visibility_M_preflight.json',dict(passed=True,frames=cursor,checks=['initial C parity on actual frames','all303632 readable TRAIN/VAL frames encoded','history role/eye/gap isolation','only current and past features','unknown not converted to blink']))
    print(dict(complete=True,TRAIN=261663,VAL=41969),flush=True)

if __name__=='__main__':main()

"""Make isolated end-to-end variants from the completed frozen-encoder test."""
from pathlib import Path
import ast
R=Path('F:/Programs/Eye_gaze/Eye_gaze_v0.9.499')
s=(R/'train_visibility_M.py').read_text(encoding='utf-8')
s=s.replace('from temporal_visibility import VisibilityHead,batch_inputs','from sequence_visibility import SequenceVisibility')
a=s.index('def load_data():');b=s.index('@torch.inference_mode()',a)
s=s[:a]+'''def load_data():
    from train_visibility_M import load_data as load_index
    from train_full_quality_local import CACHE as VIEW_CACHE
    d,tr,va=load_index();del d['features'];torch.cuda.empty_cache()
    d['images']=torch.empty((303632,2,32,48),dtype=torch.uint8,device='cuda')
    for e in read(CACHE/'complete.json')['entries']:
        stop();path=VIEW_CACHE/f"user{e['user']}_eye{e['eye']}";a,b=e['start'],e['end']
        ids=np.load(path/'frame_ids.npy');views=np.load(path/'views.npy',mmap_mode='r')
        assert len(ids)==b-a and np.array_equal(ids,d['frame'][a:b].cpu().numpy())
        for j in range(0,len(ids),1024):
            stop();x=torch.from_numpy(np.array(views[j:j+1024])).cuda();d['images'][a+j:a+j+len(x)]=x
    return d,tr,va

''' +s[b:]
s=s.replace('model(*batch_inputs(d,ids))','model.query(d,ids)')
s=s.replace("VisibilityHead(variant=='temporal')","SequenceVisibility(variant=='temporal')")
s=s.replace('opt=torch.optim.Adam(model.parameters(),lr=.001)',"opt=torch.optim.Adam([{'params':model.net.parameters(),'lr':1e-5,'lr_scale':.1},{'params':model.head.parameters(),'lr':1e-4,'lr_scale':1.}])")
s=s.replace('lr=.001;history=[];wall=0.;batch=4096','lr=.0001;history=[];wall=0.;batch=256')
s=s.replace("group['lr']=lr","group['lr']=lr*group.get('lr_scale',1.)")
s=s.replace('full_visibility_M_','full_visibility_N_')
s=s.replace('len(d[\'features\'])','len(d[\'images\'])')
s=s.replace("model='C frozen shared whole-eye/local CNN encoder + trained C base head + LayerNorm206/32/5 residual temporal head'","model='End-to-end C shared whole-eye/local CNN encoder + C base head + LayerNorm206/32/5 temporal residual; CNNlr=0.1*headlr'")
s=s.replace('cached_features_are_all_frames=True,encoder_frozen=True','all_cached_input_images=True,encoder_frozen=False')
s=s.replace('encoder_frozen=True,test_opened=False','encoder_frozen=False,test_opened=False')
s=s.replace('Full18user pooled cached-CNN visibility training, static vs causal temporal.','Full18user pooled end-to-end CNN visibility training, static vs causal temporal.')
assert 'model(*batch_inputs' not in s and "len(d['features'])" not in s
ast.parse(s);(R/'train_visibility_N.py').write_text(s,encoding='utf-8')
s=(R/'replay_visibility_M.py').read_text(encoding='utf-8').replace('full_visibility_M_','full_visibility_N_').replace('M {GATE_VARIANT}','N {GATE_VARIANT}')
ast.parse(s);(R/'replay_visibility_N.py').write_text(s,encoding='utf-8')
s=(R/'run_visibility_M_pipeline.py').read_text(encoding='utf-8').replace('full_visibility_M_','full_visibility_N_').replace("train_visibility_M.py","train_visibility_N.py").replace("replay_visibility_M.py","replay_visibility_N.py")
s=s.replace("    for variant in ['temporal','static']:","    assert read(R/'experiments/visibility_N_preflight.json')['passed']\n    for variant in ['temporal','static']:")
s=s.replace('全量M时序可见性','全量N端到端时序可见性').replace('只训练新可见性头，冻结已全量训练的CNN','可见性CNN和时序头端到端联合训练')
ast.parse(s);(R/'run_visibility_N_pipeline.py').write_text(s,encoding='utf-8')
print('N isolated end-to-end train/replay/pipeline written')

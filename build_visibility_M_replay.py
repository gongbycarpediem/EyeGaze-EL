"""Isolate the established full N16 replay with only the visibility head swapped."""
from pathlib import Path
R=Path('F:/Programs/Eye_gaze/Eye_gaze_v0.9.499')
s=(R/'replay_quality_context_warm.py').read_text(encoding='utf-8-sig')
s=s.replace("OUT=R/'experiments/full_quality_C_context_warm_replay'", "from joint_user_batches import JointPacketIF\nhy.OUT=R/'experiments/full_real_hybrid_E_joint_users'\nhy.PacketIF=JointPacketIF\nGATE_VARIANT='temporal'\nOUT=R/'experiments/full_visibility_M_temporal_replay'")
s=s.replace("R/'experiments/full_quality_C_context_warm_replay_status.json'", "R/f'experiments/full_visibility_M_{GATE_VARIANT}_replay_status.json'")
old="""    ids=np.load(dest/'frame_ids.npy');images=np.load(dest/'views.npy',mmap_mode='r');past=np.load(dest/'past_anchor_ids.npy')
    quality=np.full(n,2,np.int64)
    for a in range(0,len(ids),512):
        stop();x=torch.from_numpy(np.array(images[a:a+512])).cuda().float()/255;logits,ratio=gate(x);quality[ids[a:a+len(x)]]=logits.argmax(1).cpu().numpy()
"""
new="""    ids=np.load(dest/'frame_ids.npy');past=np.load(dest/'past_anchor_ids.npy')
    quality=np.full(n,2,np.int64)
    # Predictions came from current and strictly causal previous2 cached features.
    # No teacher quality or current/future pupil geometry entered the classifier.
    with np.load(R/f'experiments/full_visibility_M_{GATE_VARIANT}/predictions/user{entry["user"]}_eye{entry["eye"]}.npz') as q:
        assert np.array_equal(q['frame'],ids)
        quality[ids]=q['quality']
"""
assert old in s;s=s.replace(old,new)
s=s.replace("int(mask.sum())*387344", "int(mask.sum())*(387344+6752)")
s=s.replace("source='whole VAL replay, unchanged learned C gate with its A crop CNN + full warm context E CNN / sphere SNN, fixed rawN16, all invalid predictions NaN, reset then waitN'", "source=f'whole VAL replay, M {GATE_VARIANT} learned visibility + fixed E gaze CNN/SNN; rawN16, rejected predictions NaN/reset/waitN; cached past features, no teacher gating'")
s=s.replace("if __name__=='__main__':\n    try:main()", "if __name__=='__main__':\n    import argparse\n    ap=argparse.ArgumentParser();ap.add_argument('--variant',choices=['static','temporal'],required=True);args=ap.parse_args()\n    GATE_VARIANT=args.variant;OUT=R/f'experiments/full_visibility_M_{GATE_VARIANT}_replay'\n    try:main()")
import ast
ast.parse(s)
(R/'replay_visibility_M.py').write_text(s,encoding='utf-8')
print('Isolated full replay written; E gaze model, M visibility and extra6752 MAC/frame')

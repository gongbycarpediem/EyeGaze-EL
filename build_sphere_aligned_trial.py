"""Stage isolated K experiment from the already verified full-data trainers."""
from pathlib import Path

R = Path('F:/Programs/Eye_gaze/Eye_gaze_v0.9.499')
S = Path(__file__).resolve().parent

def replace_once(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new, 1)

text = (R/'train_full_context_warm.py').read_text(encoding='utf-8-sig')
text = replace_once(text, "MODE=os.environ.get('CONTEXT_WARM_MODE','frozen')", "MODE='joint'")
text = replace_once(text, "OUT=R/f'experiments/full_real_anchor_context_warm_{MODE}'", "OUT=R/'experiments/full_real_anchor_K_sphere_aligned'\nfrom sphere_batch_mapping import CAL_KEYS, calibration_fields, mapped_ray, calibration_lookup")
text = text.replace("R/f'experiments/full_anchor_context_warm_{MODE}_status.json'", "R/'experiments/full_anchor_K_sphere_aligned_status.json'")
text = replace_once(text, "host={k:[] for k in ('geometry','reference','nominal','quality','area','user','split','mean','scale','weight')}", "host={k:[] for k in ('geometry','reference','nominal','quality','area','user','split',*CAL_KEYS)}\n    lookup=calibration_lookup()")
text = replace_once(text, "for k in ('mean','scale','weight'):host[k].append(np.broadcast_to(np.asarray(cal[k],np.float32),(n,*np.asarray(cal[k]).shape)))", "meta=lookup[(u,eye)]\n        assert meta['calibration']==cal\n        for k,v in calibration_fields(meta,n).items():host[k].append(v)")
text = replace_once(text, "data['images']=images", "data['sphere_valid']=data['sphere_valid'].bool()\n    original_valid=torch.isfinite(data['reference']).all(1)\n    assert torch.isfinite(data['geometry'][original_valid,:2]).all()\n    data['reference']=torch.full_like(data['reference'],float('nan'))\n    ids=torch.where(original_valid)[0]\n    with torch.no_grad():data['reference'][ids]=mapped_ray(data['geometry'][ids,:2],data,ids)\n    assert torch.equal(torch.isfinite(data['reference']).all(1),original_valid)\n    data['images']=images")
text = replace_once(text, "tr=torch.where(data['split']==0)[0];va=torch.where(data['split']==1)[0]", "tr=torch.where(data['split']==0)[0];va=torch.where(data['split']==1)[0]\n    assert len(tr)==261663 and len(va)==41969\n    assert sorted(data['user'][tr].unique().tolist())==[1,*range(4,21)]")
text = replace_once(text, "rays=tensor_ray(o['center'],data['mean'][ids],data['scale'][ids],data['weight'][ids])", "rays=mapped_ray(o['center'],data,ids)")
text = replace_once(text, "rays=tensor_ray(o['center'][ray_valid],data['mean'][ids][ray_valid],data['scale'][ids][ray_valid],data['weight'][ids][ray_valid])", "rays=mapped_ray(o['center'][ray_valid],data,ids[ray_valid])")
text = replace_once(text, "source=R/'experiments/full_real_anchor_A/best.pt'", "source=R/'experiments/full_real_anchor_context_warm_joint/best.pt'")
text = replace_once(text, "missing,unexpected=model.load_state_dict(initial['model'],strict=False)\n    assert missing and all(k.startswith('cnn.context.') for k in missing) and not unexpected", "model.load_state_dict(initial['model'],strict=True)")
text = text.replace("E/{MODE} full-recording context CNN warm-start from converged A; matched zero-branch initial outputs", "K full-recording context CNN warm-start from E; sphere angular objective and checkpoint selection")
text = text.replace("same4x6 context architecture; pretrainedA local branch, zero context projection; frozen vs joint update", "Unchanged E architecture; only angular loss/reference/checkpoint mapping aligned to downstream sphere CAL (existing fallback retained)")
text = text.replace("initial_pretrained_A_reference", "initial_pretrained_E_sphere_reference")
text = text.replace("label_kind='calibrated teacher pupil reference; nominal fixation metric separately reported'", "label_kind='same downstream sphere CAL teacher pupil reference; original finite mask; nominal fixation metric separately reported'")
text = text.replace("source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),context_model_sha256", "mapping_source_sha256=hashlib.sha256((R/'sphere_batch_mapping.py').read_bytes()).hexdigest(),calibration_inventory='experiments/full_real_hybrid_E_joint_users/cache_inventory.json',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),context_model_sha256")
(S/'train_full_context_sphere_aligned.py').write_text(text, encoding='utf-8')

text=(R/'train_full_hybrid_joint_users.py').read_text(encoding='utf-8-sig')
text=replace_once(text, "hy=importlib.import_module('train_full_hybrid_context_warm' if variant=='E' else 'train_full_hybrid_context_gated')", "from prepare_sphere_aligned_cache import configured_hybrid\n    hy=configured_hybrid()")
text=replace_once(text, "source=hy.OUT;out=R/f'experiments/full_real_hybrid_{variant}_joint_users'", "source=hy.OUT;out=source")
text=text.replace("choices=['E','J']", "choices=['K']")
(S/'train_full_hybrid_sphere_aligned.py').write_text(text,encoding='utf-8')
print('Staged K full CNN and globally mixed SNN trainers.')

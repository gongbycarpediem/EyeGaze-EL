from pathlib import Path
import ast,json
R=Path('F:/Programs/Eye_gaze/Eye_gaze_v0.9.499')
source=R/'run_full_time_pipeline.py';s=source.read_text(encoding='utf-8')
start=s.index("    while not (R/'experiments/full_CE_seed4307_pipeline/complete.json').exists():")
end=s.index("    assert (R/'experiments/full_time_cache_inventory.json').exists()",start)
s=s[:start]+s[end:]
s=s.replace('Full time-conditioned IF experiment, after the active matched-seed pair.','Full time-conditioned IF experiment alongside the independent matched-seed pair.')
ast.parse(s);p=R/'run_full_time_parallel_pipeline.py';assert not p.exists();p.write_text(s,encoding='utf-8')
p=R/'experiments/full_time_plan.json';plan=json.loads(p.read_text());plan.update(wait_for=None,execution='Independent full F training and replay in parallel with C/E SNN second-seed pair; both use completed E3407 baseline. More than6GiB free required before CUDA, separate artifacts/locks.',timing_scope='Wall times under concurrent training; no isolated acceleration claim');p.write_text(json.dumps(plan,indent=2),encoding='utf-8')
print('Parallel full F supervisor prepared; existing trainer and queue sources unchanged')

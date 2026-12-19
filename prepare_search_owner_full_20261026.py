from pathlib import Path
from datetime import datetime, timezone
import json
R=Path('F:/Programs/Eye_gaze/Eye_gaze_v0.9.499')
mapping={
 'shared_anchor_controller':'search_anchor_controller',
 'train_full_quality_shared_owner':'train_full_quality_search_owner',
 'replay_quality_shared_owner':'replay_quality_search_owner',
 'summarize_shared_owner':'summarize_search_owner',
 'run_full_shared_owner_pipeline':'run_full_search_owner_pipeline',
 'full_quality_H_shared':'full_quality_I_search',
 'full_quality_gate_H_shared':'full_quality_gate_I_search',
 'full_shared_owner':'full_search_owner',
 'SHARED_OWNER_MODE':'SEARCH_OWNER_MODE',
 'H_initial':'I_initial',
 'H_adapted':'I_adapted',
 'H_reference_deg':'I_reference_deg',
}
def transform(s):
    for a,b in mapping.items():s=s.replace(a,b)
    return s
def write(name,text):
    path=R/name;assert not path.exists(),path;path.write_text(text,encoding='utf-8')

s=transform((R/'shared_anchor_controller.py').read_text())
s=s.replace('One causal CNN owner for quality ROI and gaze; invalid -> global reacquisition.',
 'One CNN owner, tracking versus search states; invalid gaze never disables eye search.')
s=s.replace('self.anchor=-1;self.last_i=-1;', 'self.anchor=-1;self.tracking=False;self.last_i=-1;')
s=s.replace('t-self.last_t>80000:self.anchor=-1','t-self.last_t>80000:self.anchor=-1;self.tracking=False')
s=s.replace('if not self.allowed:self.anchor=-1','if not self.allowed:self.anchor=-1;self.tracking=False')
old='''        if not self.allowed or quality!=0:
            self.anchor=-1;return False
        if self.anchor<0 or i-self.anchor>=4:
            self.anchor=i;return True
        return False'''
new='''        if not self.allowed:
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
        return refresh'''
assert old in s;s=s.replace(old,new)
s=s.replace("crop_geometry='shared strictly-past gaze CNN anchor; predicted invalid resets ROI to global view; current CNN refresh occurs only after classification'",
 "search_CNN_refreshes=int(np.count_nonzero(s['quality'][np.asarray(s['refresh'],np.int64)]!=0)),crop_geometry='strictly-past shared CNN; rejected state keeps stride4 search ROI only; first accepted frame refreshes new gaze anchor; gap/role/unreadable resets all'")
s=s.replace("assert past[7]==past[10]==past[15]==past[18]==past[20]==past[25]==past[28]==-1", "assert past[7]>=0 and past[10]>=0 and past[15]>=0 and past[25]==24\n    assert past[18]==past[20]==past[28]==-1")
s=s.replace("assert not np.intersect1d(refresh,np.flatnonzero((quality!=0)|~valid)).size", "assert not np.intersect1d(refresh,np.flatnonzero(~valid)).size\n    assert np.intersect1d(refresh,np.flatnonzero(quality!=0)).size>0\n    for first_valid in [10,15,18,20,25,28]: assert first_valid in refresh")
s=s.replace("'invalid or gap/role reset to global'", "'invalid clears tracking but keeps search; gap/role/unreadable clear all'")
s=s.replace("'no CNN refresh on rejected/unreadable'", "'stride4 quality-only search on rejected; no unreadable refresh; acceptance refreshes own anchor'")
s=s.replace('PASS shared causal CNN owner, NaN/reset anchor schedule, full-input routing checks', 'PASS separate tracking/search states, causal shared CNN, first-valid reacquisition and full rawN16 mapping')
write('search_anchor_controller.py',s)

for source,target in [('train_full_quality_shared_owner.py','train_full_quality_search_owner.py'),('replay_quality_shared_owner.py','replay_quality_search_owner.py'),('summarize_shared_owner.py','summarize_search_owner.py'),('run_full_shared_owner_pipeline.py','run_full_search_owner_pipeline.py')]:
    s=transform((R/source).read_text())
    s=s.replace('shared-owner causal rollout crops','search-owner causal rollout crops')
    s=s.replace('predicted invalid resets to whole-eye fallback','predicted invalid retains quality-only stride4 CNN search; first accepted frame refreshes new gaze anchor')
    s=s.replace('whole-eye fallback after predicted invalid','quality-only CNN search during predicted invalid and fresh gaze reacquisition')
    s=s.replace("assert np.all(quality[refresh]==0) and np.all(role[refresh]&readable[refresh])", "assert np.all(role[refresh]&readable[refresh])")
    s=s.replace('terminal_or_unused_CNN_calls=len(union-(gate_calls|gaze_calls))', 'search_CNN_calls=int(np.count_nonzero(quality[refresh]!=0)),terminal_or_unused_CNN_calls=len(union-(gate_calls|gaze_calls))')
    s=s.replace('quality ROI and gaze; invalid -> global reacquisition','quality ROI and gaze; invalid -> bounded quality-only CNN search')
    if source=='summarize_shared_owner.py':
        s=s.replace("'I_initial':'full_quality_I_search_initial_replay'", "'H_initial':'full_quality_H_shared_initial_replay','H_adapted':'full_quality_H_shared_best_replay','I_initial':'full_quality_I_search_initial_replay'")
        s=s.replace("conservative for H", "conservative for I")
    write(target,s)

plan=dict(utc=datetime.now(timezone.utc).isoformat(),hypothesis='H discarded eye-search geometry whenever quality rejected: initial fullVAL coverage fell84.0%->58.3%; adapted gate recovered88.5% but invalid outputs688->1398. Separate NaN gaze tracking from low-frequency eye search.',
 method='Single strictly-past CNN owner. Rejected state keeps search ROI, refreshes CNN every4frames for quality only, clears raw-N/SNN gaze history. First accepted frame always starts fresh gaze CNN anchor and waits freshN16; valid tracking refreshes every4frames. Gap/role/unreadable reset all. Full-eye fallback only without any past searchable frame.',
 model='Frozen E3407 jointCNN and32IF SNN; initial existing E aligned quality gate; train all gate parameters on new causal inputs.',
 training_frames=261663,VAL_readable_frames=41969,full_TRAIN_VAL_streams=44,epoch_cap=None,patience=5,halvings=5,continue_after_fifth=True,
 initial_gate='experiments/full_quality_gate_E_aligned/best.pt',
 validation='Fresh feedback-driven full8stream VAL initial and adapted, all actual refreshes including rejected search and terminal calls. Compare reference/nominal/common-support angles, coverage, invalid output and recovery, against E and rejectedH.',
 test_opened=False,all_artifacts_F=True)
(R/'experiments/full_search_owner_plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
print('Prepared I quality-only search + fresh gaze reacquisition full pipeline')

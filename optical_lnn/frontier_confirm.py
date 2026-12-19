"""Freeze two LNN configurations for matched six-member comparisons."""
import json
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE/'frontier'
CFC=('join','join_short','join_long','join_clean')
RELAX=('join_exp','join_two','join_raw_two')


def main():
    val={a:json.loads((ROOT/(a+'_3407')/'complete.json').read_text())['selected']['all_deg']
         for a in CFC+RELAX}
    history=[min(arms,key=val.get) for arms in (CFC,RELAX)]
    repeat=[a+'_repeat' for a in history]
    plan=dict(history=history,repeat=repeat,screening=val,seeds=[3407,3408,3409],
              fixed_epochs=10,new_seeds=[5501,5502,5503],test_opened=False,
              ensemble='equal native-pixel centers; 1 view primary, 4 reflections secondary',
              score='user macro calibrated pupil reference, before rejection')
    dest=ROOT/'plan.json'
    if dest.exists(): assert json.loads(dest.read_text())==plan
    else: dest.write_text(json.dumps(plan,indent=2),encoding='utf-8')
    print(plan,flush=True)
    for script,arms in [('fusion_lnn.py',history+repeat),('fixed_epochs.py',history+repeat)]:
        subprocess.run([sys.executable,'-B',str(HERE/script),*arms],cwd=HERE,check=True)


if __name__=='__main__': main()

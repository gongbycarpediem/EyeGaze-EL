"""November 2 research fork: image SSM and genuinely event-by-event sensing."""
from pathlib import Path
from datetime import datetime, timezone
import json, os, sys, time
import numpy as np
R=Path(__file__).resolve().parent
OLD=R.parent/'Eye_gaze_v0.9.499'
sys.path.insert(0,str(R/'deps'))
sys.path.insert(0,str(OLD))
sys.path.append(str(R.parent/'Eye_gaze_v0.9.12/deps'))
sys.path.append(str(R.parent/'Eye_gaze_v0.9.443'))
TRAIN=[1,*range(4,21)]
VAL=[2,21,22,23]
for d in ('data','experiments','reports','logs'): (R/d).mkdir(exist_ok=True)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    # A short Windows reader/scanner lock must not abort a training epoch.
    for attempt in range(10):
        try:tmp.replace(p);return
        except PermissionError as ex:
            if getattr(ex,'winerror',None) not in (5,32,33) or attempt==9:raise
            time.sleep(min(.02*(2**attempt),.25))
def now():return datetime.now(timezone.utc).isoformat()
def stop():
    # Architecture retirement applies to old entry points only. Importing their
    # stream/data helpers in a new joint SNN+SSM trainer remains supported.
    retired=R/'reports/retired_raw_trainers.json'
    if retired.exists() and Path(sys.argv[0]).name in read(retired)['scripts']:
        raise KeyboardInterrupt(read(retired)['reason'])
    if retired.exists() and Path(sys.argv[0]).name=='train.py' and '--model' in sys.argv:
        if sys.argv[sys.argv.index('--model')+1] in ('event_shared','event_moe','event_spatial'):
            raise KeyboardInterrupt('Retired quantized readout: retain results as historical controls only')
    # New user request resumes this research fork; the completed F499 remains paused.
    for base in (R,R.parent):
        for name in ('STOP','STOP.txt','STOP_TRAINING','STOP_TRAINING.txt'):
            if (base/name).exists():raise KeyboardInterrupt(str(base/name))
def status(name,stage,**kw):save(R/'experiments'/f'{name}_status.json',dict(utc=now(),pid=os.getpid(),stage=stage,**kw))
def entries():
    inv=read(OLD/'experiments/full_training_inventory.json')
    return [e for e in inv['entries'] if e['user'] in TRAIN+VAL]

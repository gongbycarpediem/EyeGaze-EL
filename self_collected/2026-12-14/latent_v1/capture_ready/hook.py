"""Sidecar-only recorder. No dependencies outside the Python standard library.
Use from the acquisition app's I/O worker, after capturing timestamps in its display loop.
"""
from pathlib import Path
import csv,json,math
SCHEMA='eye-sidecar-1'
FIELDS={
    'presentation':'sequence,frame_id,stimulus_id,kind,planned_ns,submit_ns,present_ns,x_mm,y_mm,visible',
    'sync':'pulse_id,device_us,host_ns,source',
    'pupil':'observation_id,frame_id,device_us,start_us,end_us,raw_x,raw_y,corrected_x,corrected_y,method,valid,blink,annotator',
    'reference':'device_us,yaw_deg,pitch_deg,source,valid',
    'pose':'host_ns,x_mm,y_mm,z_mm,yaw_deg,pitch_deg,roll_deg,valid',
}
REQUIRED=('subject','eye','mount_id','trial_id','sensor_size','screen_mm','screen_px','eye_origin_mm',
          'camera_intrinsics','eye_to_camera','polarity_map','event_settings','clock','stimulus_seed')
class Recorder:
    def __init__(self,trial_dir,meta):
        missing=set(REQUIRED)-meta.keys()
        if missing:raise ValueError('metadata missing '+str(sorted(missing)))
        if meta['eye'] not in ('left','right') or not meta['mount_id']:raise ValueError('eye or mount_id')
        self.root=Path(trial_dir)/'gaze_sidecar_v1'
        self.root.mkdir(parents=True,exist_ok=False)
        (self.root/'meta.json').write_text(json.dumps(dict(meta,schema=SCHEMA),allow_nan=False,ensure_ascii=False,indent=2),encoding='utf-8')
        self.files={};self.writers={}
        for name,cols in FIELDS.items():
            f=(self.root/(name+'.csv')).open('x',encoding='utf-8',newline='')
            writer=csv.DictWriter(f,fieldnames=cols.split(','))
            writer.writeheader();self.files[name]=f;self.writers[name]=writer
    def log(self,stream,**row):
        cols=FIELDS[stream].split(',')
        if set(cols)!=set(row):raise ValueError(str(set(cols)^set(row)))
        if any(isinstance(x,float) and not math.isfinite(x) for x in row.values()):raise ValueError('non-finite')
        self.writers[stream].writerow(row)
    def __enter__(self):return self
    def __exit__(self,ty,ex,tb):
        for f in self.files.values():f.close()
        if ty is None:(self.root/'COMPLETE').write_text(SCHEMA,encoding='utf-8')
def protocol(seed=42):
    """Generate screen-centered millimetre targets at 30 Hz, with independently shuffled blocks."""
    import random
    rng=random.Random(seed)
    points=[(x,y) for y in (-72,0,72) for x in (-115,0,115)]
    verify=[(0,0),(-57,-36),(57,-36),(57,36),(-57,36)]
    def block(kind,pts,dwell):
        rng.shuffle(pts)
        for j,(x,y) in enumerate(pts):
            for k in range(dwell):
                yield kind,j,k,x,y
    yield from block('calibration',points,54)
    yield from block('check',verify,48)
    pairs=[(sign,period) for period in (68,102,136) for sign in (-1,1)]
    rng.shuffle(pairs)
    for sign,n in pairs:
        initial=rng.random()*2*math.pi
        for k in range(3*n):
            a=initial+sign*k*2*math.pi/n
            yield f'circle_{sign}_{n}',k//n,k% n,82*math.cos(a),82*math.sin(a)
    yield from block('step',[(x,y) for x in (-93,0,93) for y in (-50,0,50)],36)
    yield from block('check_end',verify,48)
def plan_csv(path,seed=42):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['sequence','frame_id','kind','stimulus_id','frame_in_block','planned_relative_ns','x_mm','y_mm'])
        for i,(kind,j,k,x,y) in enumerate(protocol(seed)):
            w.writerow([i,i,kind,str(kind)+'_'+str(j),k,round(i*1e9/30),round(x,6),round(y,6)])
if __name__=='__main__':plan_csv(Path(__file__).with_name('plan_30hz.csv'))

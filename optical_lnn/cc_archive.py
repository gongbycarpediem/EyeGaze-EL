"""Package the executed paths, weights, metadata, and full unrounded output."""
from cc_metric import *
import zipfile

def build():
    content={}
    def add(p):
        content[p.relative_to(HERE).as_posix()]=p.read_bytes()
    for p in HERE.glob('cc_*.py'):add(p)
    for name in ('zero_data','zero_cal','goal_motion'):add(HERE/(name+'.py'))
    # Omit dormant legacy entrypoints and decoders. Retain imported math exactly.
    for name,stop in [('zero_metrics','def all_rays'),('goal_predict','def frame('),
        ('goal_drift',"if __name__"),('goal_replay','def views('),
        ('goal_train','def fit('),('goal_align',"if __name__"),('goal_geometry',"if __name__"),
        ('goal_track',"if __name__"),('zero_train','def score('),('zero_residual',"if __name__")]:
        text=(HERE/(name+'.py')).read_text(encoding='utf-8').split(stop,1)[0]
        if name=='goal_replay':text=text.replace('from goal_delay import extend\n','')
        if name=='zero_train':text=text.replace(',msvcrt\n','\n')
        compile(text,name,'exec')
        content[name+'.py']=text.encode()
    for ext,names in [
        ('npz','mapper original predictions cal_keys shift_keys truth extra train_preds7201 train_preds7301'),
        ('json','audit_raw audit_replay audit_final hold prefix coverage metrics protocol repeat_lock readout_lock experiments extra region_lock pixels')]:
        for n in names.split():add(DEST/f'{n}.{ext}')
    for path in sorted(DEST.glob('*/run.json')):
        add(path)
        add(path.parent/'start.json')
        add(path.parent/'trained.pt')
    for name in ('LNN_continuous.md','LNN_response.png','LNN_screen_frames.csv'):add(HERE/name)
    manifest={k:hashlib.sha256(b).hexdigest() for k,b in content.items()}
    content['manifest.json']=json.dumps(manifest,indent=2,sort_keys=True).encode()
    output=HERE/'LNN_continuous.zip'
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name,blob in sorted(content.items()):z.writestr(name,blob)
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None
        for k,h in manifest.items():assert hashlib.sha256(z.read(k)).hexdigest()==h
    print(len(manifest),output.stat().st_size,digest(output))

if __name__=='__main__':build()

"""Package results and integration files. No original camera recordings or material textures."""
from common import *
import re
def archive(name,index):
    dest=P/name
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as out:
        for key,f in sorted(index.items()):out.write(f,key)
        out.writestr('SHA256.txt',''.join(f'{sha(f)}  {key}\n' for key,f in sorted(index.items())))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        for key,f in index.items():assert hashlib.sha256(z.read(key)).hexdigest()==sha(f)
    print(name,len(index),dest.stat().st_size,sha(dest))
if __name__=='__main__':
    for doc in [P/'README.md',P/'capture_ready/README.md']:
        for path in re.findall(r'\]\(([^)]+)\)',doc.read_text(encoding='utf-8')):
            assert (doc.parent/path).is_file(),path
    cap={f.relative_to(P).as_posix():f for f in (P/'capture_ready').iterdir() if f.is_file()}
    archive('capture_ready.zip',cap)
    paths=dict(cap)
    for sub in ('','run42','run43','run44','generated','report'):
        for f in (P/sub).iterdir():
            if f.is_file() and f.suffix in ('.json','.py','.pt','.ps1','.md','.png','.npz','.npy','.csv'):
                paths[f.relative_to(P).as_posix()]=f
    for name in ['__init__.py','simulate.py']:
        paths['Eyegaze_data_generator/src/speck_lab/'+name]=GEN/'src/speck_lab'/name
    paths['calibration/temporary_calibration.json']=S/'angular/temporary_calibration.json'
    archive('latent_gaze_v1.zip',paths)

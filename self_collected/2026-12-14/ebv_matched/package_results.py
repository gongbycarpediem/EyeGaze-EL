"""Export weights and prediction evidence, excluding source recordings and large tensor caches."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import csv,re,hashlib
D=Path(__file__).resolve().parent
R=D/'results'
files=[*D.glob('*.md'),*D.glob('*.py'),*D.glob('*.csv'),*D.glob('*/best.pt'),*D.glob('*/log.jsonl'),*R.glob('*.csv'),R/'index.html']
assert len(list(D.glob('*/best.pt')))==11
with (R/'checkpoints.csv').open(encoding='utf-8-sig') as fp:
    ck=list(csv.DictReader(fp))
    assert len(ck)==11
    for row in ck:
        assert hashlib.sha256((D/row['run']/'best.pt').read_bytes()).hexdigest()==row['sha256']
for f in re.findall('href="(.*?)"',(R/'index.html').read_text(encoding='utf-8')):
    assert (R/f) in files and (R/f).is_file()
zpath=D/'EBV_self_results.zip'
with ZipFile(zpath,'w',compression=ZIP_DEFLATED,compresslevel=5) as z:
    for p in sorted(files):z.write(p,p.relative_to(D).as_posix())
with ZipFile(zpath) as z:
    assert z.testzip() is None
    print('Verified',len(z.namelist()),'files,',zpath.stat().st_size,'bytes')

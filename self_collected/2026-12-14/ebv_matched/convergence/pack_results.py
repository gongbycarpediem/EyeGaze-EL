"""Bundle results, source, weights and hash list. Large input caches and original recordings stay local."""
from pathlib import Path
import csv,hashlib,json,zipfile
P=Path(__file__).resolve().parent
D=P.parent
S=D.parent
dest=P/'convergence_results.zip'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
def main():
    items=[S/'angle_eval.py',S/'prepare.py',S/'filter_test.py',S/'filtered_records.csv',S/'angular/temporary_calibration.json',S/'angular/summary.csv',
           D/'fit.py',D/'fullrate/best.pt',D/'fullrate/log.jsonl',D/'label_check.py',D/'quantity.py',D/'prepare_ebv.py']
    for base in [P,P/'audit']:
        for pat in ['*.csv','*.npz','*.py','*.md','*.png','*.html','*/best.pt','*/history.jsonl','*/complete.json','*/predictions.npz']:
            items.extend(base.glob(pat))
    items=sorted(set(p for p in items if p.is_file()))
    assert len([p for p in items if p.name=='best.pt'])==25
    assert len([p for p in items if p.name=='complete.json'])==24
    with (P/'small_runs.csv').open(encoding='utf-8-sig') as f:
        check=list(csv.DictReader(f))
    assert len(check)==9
    for row in check:
        original=D/row['source']
        assert sha(original)==row['sha256']
        items.append(original)
        if int(row['n'])==27:items.append(original.parent/'log.jsonl')
    items.extend([D/'quantity/runs.csv',D/'quantity/log.csv'])
    items=sorted(set(items))
    assert all(P/n in items for n in ('README.md','summary.csv','runs.csv','predictions.csv','diagnostic_record.csv','audit/results.csv','comparison.png','curves.png'))
    with (P/'runs.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            assert row['sha256']==sha(P/f"{row['size']}_{row['arm']}_{row['seed']}"/'best.pt')
    tmp=dest.with_suffix('.tmp')
    rel=lambda p:p.relative_to(S).as_posix()
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in items:z.write(p,rel(p))
        z.writestr('sha256.txt',''.join(f'{sha(p)}  {rel(p)}\n' for p in items))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(items)+1
        assert all(hashlib.sha256(z.read(rel(p))).hexdigest()==sha(p) for p in items)
    tmp.replace(dest)
    print(dest.name,dest.stat().st_size,len(items)+1,sha(dest))
if __name__=='__main__':main()

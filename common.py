from pathlib import Path
import csv,gzip
from collections import defaultdict
assert __debug__, 'Run without -O'
import os
ROOT=Path(os.environ.get('HIBISIT_ARCHIVE',Path(__file__).resolve().parent.parent)).resolve()
F={int(p.name[:2]):p for p in (ROOT/'results').iterdir() if p.is_dir() and p.name[:2].isdigit()} if (ROOT/'results').is_dir() else {}
F[12]=Path(os.environ.get('HIBISIT_OUTPUT', 'reproduced')).resolve()
M='HiBiSiT-DTI'
DS={'kiba_v1':'KIBA','davis_v1':'Davis'}
RS={'random_pair':'Warm start','cold_drug':'Drug cold start','cold_protein':'Target cold start'}
METRICS='AP AUPR AUROC MCC ACC PPV TPR F1'.split()
def primary(r):return 'AP' if r=='random_pair' else 'AUROC'
def read(path):
    fn=gzip.open if path.suffix=='.gz' else open
    with fn(path,'rt',encoding='utf-8-sig',newline='') as fh:return list(csv.DictReader(fh))
def write(path,s):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(s.strip()+'\n',encoding='utf8')
def save(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',encoding='utf8',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def groups(rows,fields):
    out=defaultdict(list)
    for row in rows:out[tuple(row[k] for k in fields.split())].append(row)
    return out
def idx(rows,fields):
    out=groups(rows,fields)
    assert all(len(v)==1 for v in out.values())
    return {k:v[0] for k,v in out.items()}
def check(a,b,detail):
    assert abs(float(a)-float(b))<1e-9,(detail,a,b)

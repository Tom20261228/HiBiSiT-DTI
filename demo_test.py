"""Smoke-test the synthetic model and check query order and probability range."""
from pathlib import Path
import csv, tempfile, subprocess, sys, math
here=Path(__file__).resolve().parent
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'scores.csv'
        subprocess.run([sys.executable,'-B',str(here/'model/run.py'),'--demo','--cache',str(Path(tmp)/'cache'),'--output',str(f)],check=True)
        with f.open(encoding='utf-8-sig') as h:rows=list(csv.DictReader(h))
        with (here/'example/queries.csv').open(encoding='utf-8-sig') as h:q=list(csv.DictReader(h))
        if not (len(rows)==len(q)==44 and all(a['pair_id']==b['pair_id'] and 0<=float(a['score'])<=1 for a,b in zip(rows,q))):
            raise ValueError('Unexpected demo output')
        print('Passed the 44-query smoke test.')

"""Read one existing partition, preserving row order. Never reassign records."""
import argparse
from common import *
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('benchmark',type=Path)
p.add_argument('dataset',choices=DS.values())
p.add_argument('regime',choices=list(RS))
p.add_argument('fold',choices=list('12345'))
p.add_argument('destination',type=Path)
a=p.parse_args()
src=a.benchmark/a.dataset
def lookup(name,k,v):
    rows=read(src/(name+'.csv.gz'))
    d={r[k]:r[v] for r in rows}
    assert len(d)==len(rows)
    return d
drugs=lookup('drugs','drug_id','SMILES')
proteins=lookup('targets','protein_id','Protein')
pairs={r['pair_id']:r for r in read(src/'pairs.csv.gz')}
parts=read(src/a.regime/a.fold/'partition.csv.gz')
assert len(parts)==len(pairs) and {r['pair_id'] for r in parts}==pairs.keys()
a.destination.mkdir(parents=True,exist_ok=False)
for part,name in [('train','train'),('test','queries')]:
    rows=[]
    for row in parts:
        if row['partition']!=part:continue
        pair=pairs[row['pair_id']]
        item={k:pair[k] for k in ('pair_id','drug_id','protein_id')}
        item.update(SMILES=drugs[pair['drug_id']],Protein=proteins[pair['protein_id']])
        if part=='train':item['Y']=pair['Y']
        rows.append(item)
    save(a.destination/(name+'.csv'),rows)
    print(part,len(rows))

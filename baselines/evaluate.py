"""Score already sealed baseline predictions in a separate process, using fixed test rows."""
import argparse, json, csv, gzip, hashlib, sys
from pathlib import Path
from prepare import HERE, METHODS
sys.path.insert(0,str(HERE.parent))
from replay import score

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--benchmark',type=Path,required=True)
    p.add_argument('--archive',type=Path,default=HERE.parents[1])
    args=p.parse_args()
    if not __debug__:p.error('Do not use -O')
    doc=json.loads((args.run/'sealed.json').read_text('utf8'))
    pred=args.run/'predictions.csv'
    if hashlib.sha256(pred.read_bytes()).hexdigest()!=doc['pred']:
        raise ValueError('Prediction file changed since sealing')
    info=doc['details']
    d,r,i=info['dataset'],info['regime'],info['fold']
    assert info['method'] in METHODS and d in ('KIBA','Davis')
    assert r in ('random_pair','cold_drug','cold_protein') and i in range(1,6)
    with pred.open(encoding='utf-8-sig',newline='') as stream:records=list(csv.DictReader(stream))
    with gzip.open(args.archive/'data'/d/r/f'fold{i}_split.csv.gz','rt',encoding='utf-8-sig',newline='') as stream:
        keys=[v['row'] for v in csv.DictReader(stream) if v['partition']=='test']
    assert [v['pair_id'] for v in records]==keys and len(keys)==len(set(keys))
    with gzip.open(args.benchmark/d/'pairs.csv.gz','rt',encoding='utf-8-sig',newline='') as stream:
        y={v['pair_id']:int(v['Y']) for v in csv.DictReader(stream)}
    metrics=score(records,'y_score',y,0.5)
    print(json.dumps(dict(method=info['method'],dataset=d,regime=r,fold=i,n=len(keys),
                          **{k:metrics[k] for k in ['AP','AUPR','AUROC']}),indent=2))

if __name__=='__main__':main()

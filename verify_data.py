"""Read-only checks of the exported assignments, predictions, and optional original inputs."""
from common import *
from replay import score
import argparse,hashlib,statistics,math
from itertools import groupby
def sha(s):return hashlib.sha256(s.encode('utf8')).hexdigest()
def check_data(source=None,labels=None):
    root=ROOT/'data'
    expected=groups(read(F[4]/'folds.csv'),'dataset regime fold')
    splits=idx(read(F[1]/'splits.csv'),'dataset regime fold')
    checklist=idx(read(root/'folds.csv'),'dataset regime fold')
    assert len(checklist)==len(splits)==30
    for ds in DS.values():
        d=root/ds
        a=read(d/'pairs.csv.gz')
        entity={r['row']:(r['drug'],r['target']) for r in a}
        assert len(set(entity.values()))==len(entity)==len(a)
        maps=[]
        for i,k in enumerate(['drugs','targets']):
            lookup={r['index']:r['input_sha256'] for r in read(d/(k+'.csv.gz'))}
            assert set(lookup)=={x[i] for x in entity.values()} and len(lookup)==len(set(lookup.values()))
            maps.append(lookup)
        if source:
            original=source/ds
            inputs=[{r[j]:sha(r[k]) for r in read(original/(f+'.csv.gz'))} for f,j,k in [('drugs','drug_id','SMILES'),('targets','protein_id','Protein')]]
            lab=read(original/'pairs.csv.gz')
            assert len(lab)==len(entity)
            y={};pids={}
            for i,r in enumerate(lab,1):
                num=str(i);di,ti=entity[num]
                assert maps[0][di]==inputs[0][r['drug_id']] and maps[1][ti]==inputs[1][r['protein_id']]
                y[num]=int(r['Y']);pids[num]=r['pair_id']
        for reg in RS:
            test_ids=set();cold=set()
            for f in '12345':
                key=ds,reg,f
                split=read(d/reg/f'fold{f}_split.csv.gz')
                values=read(d/reg/f'fold{f}_scores.csv.gz')
                assert len(split)==len(entity) and {r['row'] for r in split}==entity.keys()
                sets=[[r['row'] for r in split if r['partition']==part] for part in ('train','validation','test')]
                assert list(map(len,sets))==[int(splits[key][k]) for k in ['n_train','n_val','n_test']]==[int(checklist[key][k]) for k in ['train','validation','test']]
                assert not test_ids.intersection(sets[2]);test_ids.update(sets[2])
                assert sets[2]==[a['row'] for a in values]
                for i,m in enumerate(['cold_drug','cold_protein']):
                    tr,va,te=[{entity[j][i] for j in rows} for rows in sets]
                    if reg==m:
                        assert not (tr&va or tr&te or va&te or cold&te)
                        cold.update(te)
                    else:assert va|te<=tr
                methods={a['method'] for a in expected[key]}
                assert len(methods)==10 and set(values[0])==methods|{'row'}
                assert all(math.isfinite(float(r[m])) for r in values for m in methods)
                if source:
                    prev=original/reg/f
                    assert [(pids[a['row']],a['partition']) for a in split]==[(b['pair_id'],b['partition']) for b in read(prev/'partition.csv.gz')]
                    for a,b in zip(values,read(prev/'scores.csv.gz'),strict=True):
                        assert pids[a['row']]==b['pair_id'] and all(a[m]==b[m] for m in methods)
                        a['pair_id']=a['row']
                if labels:
                    y=labels[ds]
                    assert y.keys()==entity.keys()
                    for a in values:a["pair_id"]=a["row"]
                if source or labels:
                    for ref in expected[key]:
                        calc=score(values,ref['method'],y,float(ref['threshold']))
                        for k,v in calc.items():check(v,ref[k],(key,k))
            assert test_ids==entity.keys()
        print(ds,len(entity),'pairs, 15 saved partitions, ten methods verified',flush=True)
    tags=None
    for name,n in [('baseline_checks',9),('blind_check',2),('crossfit_checks',12),('inner_reconstruction',12)]:
        audit=read(root/'audit'/(name+'.csv'))
        batches=groups(audit,'tag')
        if tags is None:tags=set(batches)
        assert len(tags)==30 and set(batches)==tags and all(len(x)==n for x in batches.values())
        if name=='blind_check':
            assert all(r['match']=='1' and 'Y' not in r['fields'].split('|') for r in audit)
        if n==12:assert all(int(r['intersection'])==0 for r in audit)
        if name=='inner_reconstruction':
            assert all(r['reference_hash_matched']==r['query_hash_matched']=='1' for r in audit)
    print('Verified split audit records for 30 outer partitions.')
    eg=read(root/'EGFR/scores.csv.gz')
    assert len(eg)==len({x['candidate_sha256'] for x in eg})==3896
    ranks=defaultdict(list)
    for i in '12345':
        f=lambda x:float(x['f'+i])
        j=0
        for _,g in groupby(sorted(eg,key=f,reverse=True),f):
            block=list(g)
            for a in block:ranks[a['candidate_sha256']].append(j+(len(block)+1)/2)
            j+=len(block)
    assert [int(x['rank']) for x in eg]==list(range(1,len(eg)+1))
    assert sorted(eg,key=lambda a:float(a['mean_rank']))==eg
    for a in eg:
        check(statistics.mean(ranks[a['candidate_sha256']]),a['mean_rank'],'EGFR')
        check(statistics.mean(float(a['f'+i]) for i in '12345'),a['mean_score'],'EGFR score')
    lookup={a['candidate_sha256']:a for a in eg}
    pos=read(F[10]/'recovery.csv')
    assert len(pos)==len({a['candidate_sha256'] for a in pos})==9
    assert all(lookup[a['candidate_sha256']]['rank']==a['rank'] for a in pos)
    assert sum(int(a['rank'])<=10 for a in pos)==5
    assert [a['candidate_sha256'] for a in read(F[10]/'evidence.csv')]==[a['candidate_sha256'] for a in eg[:10]]
    print('Verified 3,896 EGFR ranks and recovery of 5/9 known positives.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark',type=Path,help='Authorized benchmark directory with aligned inputs and labels')
    check_data(p.parse_args().benchmark)

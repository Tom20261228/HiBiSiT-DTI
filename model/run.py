"""Run one new fit. Test labels are rejected at the input boundary."""
import argparse,csv,hashlib,sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import cd_model as cd
from kernels import encode,protein_kernels
from alignment import alignment_kernel
from sequence import SequenceEncoder

HERE=Path(__file__).resolve().parent
EX=HERE.parent/'example'
SHA='881c7176cf198ef8dec26a3c375d40eb58d0c33df95c22562ca6cc6d3f812c62'
assert __debug__, 'Run without -O'
def read(path,training):
    fields={'pair_id','drug_id','protein_id','SMILES','Protein'}
    if training:fields.add('Y')
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if set(reader.fieldnames)!=fields or len(reader.fieldnames)!=len(fields):
            raise ValueError(f'{path.name} requires exactly {sorted(fields)}')
        rows=list(reader)
    if not rows or any(set(r)!=fields or not all(r.values()) for r in rows):
        raise ValueError('Missing or malformed input')
    return rows

def run(train,query,encoder,cache,sparse):
    import shared,target_evidence,fast_evidence
    from scipy.sparse import csr_matrix
    drugs,targets={},{}
    for a in train+query:
        for key,col,reg in [('drug_id','SMILES',drugs),('protein_id','Protein',targets)]:
            if reg.setdefault(a[key],a[col])!=a[col]:raise ValueError('Inconsistent entity mapping')
    tr,q,shape,chem=encode(train,query)
    y=np.array([int(a['Y']) for a in train])
    assert set(y)=={0,1} and np.bincount(y).min()>=4
    ids=sorted(targets);seqs=[targets[t] for t in ids]
    seq=protein_kernels(ids,targets,np.unique(tr[:,1]),encoder)
    k=(seq,None,None,alignment_kernel(seqs,cache))
    transfer=shared.transfer;old=target_evidence.target_evidence
    try:
        if sparse:
            def project(kernel,obs):
                a,b=transfer(kernel,obs)
                return csr_matrix(a),b
            shared.transfer=project
            target_evidence.target_evidence=fast_evidence.target_evidence
        model=cd.JointDTI().fit(tr,y,chem,k,seqs,lambda *a,**kw:None)
        x=cd.descriptors(tr,y,q,chem,k)
        pred=model.predict(x)
        assert len(pred)==len(query) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
        assert model.base.n_iter_==160 and len(model.trees)==96
        return pred
    finally:
        shared.transfer=transfer
        target_evidence.target_evidence=old

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--demo',action='store_true',help='Built-in synthetic data and deterministic mock embeddings only')
    for k in ('train','queries','weights'):p.add_argument('--'+k,type=Path)
    p.add_argument('--output',type=Path,required=True,help='New score CSV')
    p.add_argument('--cache',type=Path,default=Path('cache'),help='Local feature cache')
    p.add_argument('--sparse',action='store_true',help='Sparse projection and selectivity implementation')
    a=p.parse_args()
    if a.output.exists():p.error('Choose a new output filename')
    if a.demo:
        if any((a.train,a.queries,a.weights)):p.error('Use demo alone')
        a.train=EX/'train.csv';a.queries=EX/'queries.csv'
        def encoder(seq):
            seed=int.from_bytes(hashlib.sha256(seq.encode()).digest()[:8],'big')
            return np.random.default_rng(seed).normal(size=640)
    else:
        if not all((a.train,a.queries,a.weights)):p.error('Provide train, queries and weights')
        reader=SequenceEncoder(a.weights,a.cache)
        if reader.cache.name!='esm2_t30_mean_chunk1022_'+SHA:raise ValueError('Unexpected ESM-2 weight hash')
        encoder=reader
    train=read(a.train,True);query=read(a.queries,False)
    with threadpool_limits(limits=1):
        preds=run(train,query,encoder,a.cache,a.sparse)
    with a.output.open('x',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(['pair_id','score'])
        w.writerows((row['pair_id'],float(v)) for row,v in zip(query,preds))
    print('Demo' if a.demo else 'Fitted model',len(train),'training pairs,',len(preds),'scores')
if __name__=='__main__':main()

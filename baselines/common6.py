from pathlib import Path
import hashlib,json,os,datetime,sys,random,csv
import numpy as np
import pandas as pd
A=Path(os.environ['HIBISIT_RUNTIME']).resolve()
SHARED=A/'features'
C=SHARED/'ConPLex'
O=SHARED/'komet'
def featdir(ds):return SHARED/'DTIAM'
U=A/'upstream'
SEED=20260912
SETS=('kiba_v1','davis_v1')
REG=('random_pair','cold_drug','cold_protein')
PARTS=('train','validation','test')
IDS=['pair_id','drug_id','protein_id']
FEAT=IDS+['SMILES','Protein']
KEYS=('AP','AUPR','AUROC')
LANES={'keras':['DeepConv-DTI','DeepDTA-binary'],'tabular':['DTIAM'],'matrix':['NRLMF-inductive','Komet-inductive'],'contrast':['ConPLex-filtered']}
METHODS=sum(LANES.values(),[])
TAGS=[f'{d}_{r}_f{i}' for d in SETS for i in range(1,6) for r in REG]
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def put(p,x):
    t=p.with_suffix('.tmp.'+str(os.getpid()))
    t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    t.replace(p)
def table(p,df):
    t=p.with_suffix('.tmp.'+str(os.getpid()))
    df.to_csv(t,index=False)
    t.replace(p)
def sanity(frames,reg):
    assert all(len(df) and (df[FEAT]!='').all().all() for df in frames)
    allrows=pd.concat(frames,ignore_index=True)
    assert allrows.pair_id.is_unique and not allrows.duplicated(['SMILES','Protein']).any()
    for col,cold in [('SMILES','cold_drug'),('Protein','cold_protein')]:
        tr,va,te=[set(df[col]) for df in frames]
        if reg==cold:assert not (tr&va or tr&te or va&te)
        else:assert va|te<=tr
    return allrows
def snap(out,**kw):put(out/'progress.json',dict(time=now(),**kw))
def sealed(out,te,score,meta):
    assert 'Y' not in te and not (out/'sealed.json').exists()
    p=te[IDS].copy()
    p['y_score']=np.asarray(score,dtype=float).reshape(-1)
    assert np.isfinite(p.y_score).all()
    table(out/'predictions.csv',p)
    put(out/'sealed.json',dict(time=now(),registry=sha(Path(__file__).resolve().parents[1]/'docs/baseline_files.csv'),pred=sha(out/'predictions.csv'),seed=SEED,details=meta))
def frozen(out,model):
    with (out/'test_started.json').open('x') as f:json.dump(dict(time=now(),chosen=model),f)

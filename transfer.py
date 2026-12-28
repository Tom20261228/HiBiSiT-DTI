"""Audit retrospective transfer rows against source support and optional destination outcomes."""
from common import *
from collections import Counter
from replay import score
import math, json

def entities(ds):
    d=ROOT/"data"/ds
    a,b=[{r["index"]:r["input_sha256"] for r in read(d/(name+".csv.gz"))}
         for name in ("drugs","targets")]
    return {r["row"]:(a[r["drug"]],b[r["target"]]) for r in read(d/"pairs.csv.gz")}

def audit(labels=None,bootstrap=False):
    data={d:entities(d) for d in DS.values()}
    folder=F[14]/'transfer'
    expected=idx(read(folder/'metrics.csv'),'source target regime')
    intervals=idx(read(folder/'intervals.csv'),'source target regime metric')
    seen=set()
    summaries,limits=[],[]
    for src,dst in [('KIBA','Davis'),('Davis','KIBA')]:
        drugs,targets=[Counter(x[i] for x in data[src].values()) for i in (0,1)]
        path=ROOT/'data/transfer'/(src+'_to_'+dst)
        counts=json.loads(path.with_name(path.name+'_selection.json').read_text('utf8'))['counts']
        rows=read(path.with_suffix('.csv.gz'))
        assert len(idx(rows,'row'))==len(rows) and sum(counts.values())==len(data[dst])
        for a in rows:
            drug,target=data[dst][a['row']]
            assert drugs[drug]==int(a['drug_support']) and targets[target]==int(a['target_support'])
            assert (bool(drugs[drug]),bool(targets[target]))=={'cold_drug':(False,True),'cold_protein':(True,False)}[a['regime']]
            assert 0<=float(a['score'])<=1
            a.update(pair_id=a['row'],drug_id=drug,protein_id=target)
            if labels:a['Y']=labels[dst][a['row']]
        for (reg,),block in groups(rows,'regime').items():
            key=src,dst,reg
            seen.add(key)
            ref=expected[key]
            assert len(block)==int(ref['n'])==counts[reg]
            assert len({a['drug_id'] for a in block})==int(ref['drugs'])
            assert len({a['protein_id'] for a in block})==int(ref['targets'])
            if labels:
                if bootstrap:
                    values,ci=stats(block,reg)
                    for row in ci:
                        rr=intervals[key+(row['metric'],)]
                        assert rr['unit']==row['unit']
                        for k in ('estimate','lower','upper','clusters','valid'):check(row[k],rr[k],(key,k))
                        limits.append(dict(source=src,target=dst,**row))
                else:values=score(block,'score',labels[dst],.5)
                for k,x in values.items():
                    if k!='regime':check(x,ref[k],(key,k))
                summaries.append(dict(source=src,target=dst,regime=reg,**{k:values[k] for k in METRICS}))
        print(src,'to',dst,len(rows),'transfer assignments verified',flush=True)
    assert seen==expected.keys()
    if labels:save(F[12]/'transfer.csv',summaries)
    if bootstrap:
        assert len(limits)==len(intervals)==24
        save(F[12]/'intervals.csv',limits)
        print('Recomputed 24 cluster bootstrap intervals.')


def stats(rows,reg):
 import numpy as np
 p=np.array([float(a['score']) for a in rows]);y=np.array([int(a['Y']) for a in rows])
 assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
 ids={a['pair_id']:int(a['Y']) for a in rows}
 assert len(ids)==len(rows) and set(y)=={0,1}
 m=score(rows,'score',ids,.5)
 g={'cold_drug':'drug_id','cold_protein':'protein_id','warm':'pair_id'}[reg]
 names,ix=np.unique([a[g] for a in rows],return_inverse=True)
 order=np.argsort(-p);pp=p[order];yy=y[order];ix=ix[order]
 ends=np.r_[np.flatnonzero(np.diff(pp)),len(y)-1]
 def metrics(count):
  w=count[ix];a=np.cumsum(w*yy)[ends];b=np.cumsum(w*(1-yy))[ends]
  used=np.diff(np.r_[0,a+b])>0
  a=a[used];b=b[used]
  if not a[-1] or not b[-1]:return
  t=np.r_[0,a/a[-1]];f=np.r_[0,b/b[-1]]
  pr=np.r_[1,a/(a+b)]
  k=np.sum(pp[ends[used]]>=.5)
  tp,fp=(a[k-1],b[k-1]) if k else (0.,0.)
  fn=a[-1]-tp;tn=b[-1]-fp
  den=math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
  return dict(AUROC=np.sum(np.diff(f)*(t[1:]+t[:-1])/2),AP=np.sum(np.diff(t)*pr[1:]),AUPR=np.sum(np.diff(t)*(pr[1:]+pr[:-1])/2),ACC=(tp+tn)/(a[-1]+b[-1]),MCC=(tp*tn-fp*fn)/den if den else 0,PPV=tp/(tp+fp) if tp+fp else 0,TPR=tp/a[-1],F1=2*tp/(2*tp+fp+fn))
 n=len(names)
 for k,v in metrics(np.ones(n)).items():assert abs(v-m[k])<1e-10
 summary=dict(regime=reg,n=len(rows),drugs=len({a['drug_id'] for a in rows}),targets=len({a['protein_id'] for a in rows}),positive=int(sum(y)),negative=int(sum(1-y)),prevalence=float(y.mean()),**m)

 ci=[]
 if reg!='warm':
  rng=np.random.default_rng(20260912)
  samples=[metrics(np.bincount(rng.integers(n,size=n),minlength=n).astype(float)) for _ in range(2000)]
  valid=[s for s in samples if s]
  for k in metrics(np.ones(n)):
   lo,hi=np.percentile([v[k] for v in valid],[2.5,97.5])
   ci.append(dict(regime=reg,metric=k,estimate=m[k],lower=float(lo),upper=float(hi),unit=g,clusters=n,valid=len(valid)))

 return summary,ci

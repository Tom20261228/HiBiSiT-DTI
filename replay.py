"""Recompute the submission summaries. Optionally verify against existing, authorized fold exports."""
from common import *
import math,statistics as st,argparse
from itertools import groupby
def score(rows,method,labels,threshold):
    obs=sorted([(float(r[method]),labels[r['pair_id']]) for r in rows],reverse=True)
    assert all(math.isfinite(v) for v,_ in obs)
    pos=sum(y for _,y in obs);neg=len(obs)-pos
    tp=fp=auc=ap=area=0;prev=1
    for _,g in groupby(obs,key=lambda z:z[0]):
        block=list(g);a=sum(y for _,y in block);b=len(block)-a
        auc+=(tp+a/2)*b;tp+=a;fp+=b
        pr=tp/(tp+fp);ap+=pr*a;area+=(prev+pr)*a/2;prev=pr
    tp=sum(y for v,y in obs if v>=threshold)
    fp=sum(v>=threshold for v,y in obs)-tp
    tn=neg-fp;fn=pos-tp
    den=math.sqrt(pos*neg*(tp+fp)*(tn+fn))
    return dict(TP=tp,TN=tn,FP=fp,FN=fn,AP=ap/pos,AUPR=area/pos,AUROC=auc/(pos*neg),
         MCC=(tp*tn-fp*fn)/den if den else 0,ACC=(tp+tn)/len(obs),
         TPR=tp/pos,PPV=tp/(tp+fp) if tp+fp else 0,F1=2*tp/(2*tp+fp+fn))
def replay(root,folds,parts):
    for ds in DS.values():
        pairs=read(root/ds/'pairs.csv.gz')
        labels={a['pair_id']:int(a['Y']) for a in pairs}
        assert len(labels)==len(pairs)==len({(a['drug_id'],a['protein_id']) for a in pairs})
        entities=[{a['pair_id']:a[k] for a in pairs} for k in ['drug_id','protein_id']]
        for reg in RS:
            seen=set();cold=set()
            for f in '12345':
                key=ds,reg,f;meta=parts[key]
                loc=root/ds/reg/f
                rows=read(loc/'partition.csv.gz')
                assert len(rows)==len(labels) and {x['pair_id'] for x in rows}==labels.keys()
                ids=[[a['pair_id'] for a in rows if a['partition']==v] for v in ('train','validation','test')]
                assert list(map(len,ids))==[int(meta[x]) for x in ['n_train','n_val','n_test']]
                assert not seen.intersection(ids[2]);seen.update(ids[2])
                for ix,field in enumerate(['cold_drug','cold_protein']):
                    a,b,c=[{entities[ix][i] for i in part} for part in ids]
                    if reg==field:
                        assert not (a&b or a&c or b&c or cold&c)
                        cold.update(c)
                    else:assert b|c<=a
                table=read(loc/'scores.csv.gz')
                assert [a['pair_id'] for a in table]==ids[2]
                assert len(folds[key])==10
                for row in folds[key]:
                    est=score(table,row['method'],labels,float(row['threshold']))
                    for k,v in est.items():check(v,row[k],(key,k))
            assert seen==labels.keys()
        print(ds,'all stored scores, identities and partition boundaries verified',flush=True)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark',type=Path,help='Optional authorized directory with saved assignments and scores')
    a=parser.parse_args()
    parts=idx(read(F[1]/'splits.csv'),'dataset regime fold')
    raw=read(F[4]/'folds.csv')
    byfold=groups(raw,'dataset regime fold')
    assert len(raw)==300 and len(parts)==30 and byfold.keys()==parts.keys()
    if a.benchmark:replay(a.benchmark,byfold,parts)
    ref=idx(read(F[4]/'summary.csv'),'dataset regime method')
    means=[];data={}
    for key,rows in groups(raw,'dataset regime method').items():
        assert sorted(x['fold'] for x in rows)==list('12345')
        row=dict(zip(['dataset','regime','method'],key))
        data[key]={}
        for k in METRICS:
            v=[float(x[k]) for x in sorted(rows,key=lambda a:a['fold'])]
            data[key][k]=v;row[k]=st.mean(v);row[k+'_sd']=st.stdev(v)
            for t in (k,k+'_sd'):check(row[t],ref[key][t],(key,t))
        means.append(row)
    assert len(means)==len(ref)==60
    save(F[12]/'summary.csv',means)
    comparisons=read(F[5]/'paired_432.csv');checks=[]
    for (ds,r,k),rows in groups(comparisons,'dataset regime metric').items():
        assert len(rows)==9
        ratio=st.mean(int(parts[ds,r,f]['n_test'])/int(parts[ds,r,f]['n_train']) for f in '12345')
        batch=[]
        for refrow in rows:
            m=refrow['baseline']
            dif=[x-y for x,y in zip(data[ds,r,M][k],data[ds,r,m][k])]
            delta=st.mean(dif);se=st.stdev(dif)*math.sqrt(.2+ratio)
            u=abs(delta)/math.hypot(delta,2*se) if se else 0
            p=(1-u)**2*(1+u/2)
            batch.append((dict(dataset=ds,regime=r,metric=k,baseline=m,difference=delta,
                           lower=delta-2.7764451052*se,upper=delta+2.7764451052*se,p=p),refrow))
        last=0
        for j,(calc,refrow) in enumerate(sorted(batch,key=lambda a:a[0]['p'])):
            calc['p_Holm']=last=min(1,max(last,(9-j)*calc['p']))
            for name in ['difference','lower','upper','p','p_Holm']:check(calc[name],refrow[name],name)
            checks.append(calc)
    assert len(checks)==432
    save(F[12]/'comparisons.csv',checks)
    for num,keys in [(6,'dataset regime variant'),(7,'dataset regime model retained_pct'),(8,'dataset regime mode')]:
        ref=idx(read(F[num]/'five_fold.csv'),keys)
        g=groups(read(F[num]/'fold_results.csv'),keys)
        assert g.keys()==ref.keys()
        for key,rows in g.items():
            assert sorted(x['fold'] for x in rows)==list('12345')
            for k in METRICS[:3]:check(st.mean(float(x[k]) for x in rows),ref[key][k],(num,key,k))
    print('Verified 60 means and SDs, 432 comparisons and ancillary five-fold means.')
if __name__=='__main__':main()

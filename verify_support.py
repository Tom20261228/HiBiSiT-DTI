"""Check archived ancillary outputs. Reads aggregates by default and authorized exports on request."""
from common import *
import argparse,hashlib,statistics,math,json
from itertools import groupby
def avg(rows,ref,fields,metrics,n):
    by=groups(rows,fields)
    assert by.keys()==ref.keys()
    for key,data in by.items():
        unit='draw' if 'draw' in data[0] else 'fold'
        assert len({r[unit] for r in data})==len(data)==n(key),key
        for k in metrics:
            if ref[key][k]:
                check(statistics.mean(float(r[k]) for r in data),ref[key][k],(key,k))
    return len(by)
def aggregates():
    folds='dataset regime fold '
    ab=idx(read(F[6]/'fold_results.csv'),folds+'variant')
    assert len(ab)==270
    for no,extra,n in [(7,'model retained_pct',1260),(8,'mode',300)]:
        rows=read(F[no]/'draw_results.csv')
        assert len(rows)==n
        fields=folds+extra
        avg(rows,idx(read(F[no]/'fold_results.csv'),fields),fields,METRICS[:3],lambda k:1 if k[-1]=='100' else 5)
        for a in rows:
            ix=(a['dataset'],a['regime'],a['fold'])
            if no==8:
                if a['mode']=='exact':assert float(a['drugs_changed'])==float(a['proteins_changed'])==0
                for k in METRICS[:3]:check(a['intact_'+k],ab[ix+('CD0',)][k],ix)
            elif a['retained_pct']=='100':
                model='CD0' if a['model']==M else 'CD4'
                for k in METRICS[:3]:check(a[k],ab[ix+(model,)][k],ix)
    main=idx(read(F[4]/'folds.csv'),folds+'method')
    checks=[('selectivity','','macro_AP_before macro_AP_after macro_AUROC_before macro_AUROC_after'),
      ('correction','','final_AP final_AUROC gain_AP gain_AUROC'),
      ('similarity','axis tier','mean_count mean_sim AP AUROC'),
      ('transfer','axis','gain_AP gain_AUROC'),('agreement','estimator stratum','share AP AUROC')]
    count=0
    for name,key,cols in checks:
        data=read(F[9]/(name+'_folds.csv'));fields='dataset regime '+key
        count+=avg(data,idx(read(F[9]/(name+'.csv')),fields),fields,cols.split(),lambda _:5)
        if name=='correction':
            for a in data:
                for k in METRICS[:3]:check(a['final_'+k],main[a['dataset'],a['regime'],a['fold'],M][k],a['dataset'])
    print('Verified 1260 history-retention and 300 randomization records,',count,'mechanism summaries.')
    timing=read(F[11]/'cost/times.csv')
    assert len(idx(timing,'dataset regime fold method'))==300
    fields='dataset regime method scope'
    avg(timing,idx(read(F[11]/'cost/cost_cv5.csv'),fields),fields,['run_s'],lambda k:5)

if __name__=='__main__':aggregates()

"""C+D: single joint base scorer with independently masked views. No outside labels, no method selection."""
import sys,hashlib
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import shared
from shared import SEED
assert SEED==20260912

def separated(tr,ref,held,hd,ht):
    """Create independent single-cold histories from the same unmasked reference.

    Preserve 0.6 * |union of the two original selections| per fold. If an
    example has two valid views, split its mass equally between them.
    """
    assert not np.intersect1d(ref,held).size
    views=[]
    chosen=np.zeros(len(held),bool)
    copies=np.zeros(len(held),int)
    for axis,entities in enumerate((hd,ht)):
        masked=np.isin(tr[:,axis],entities)
        subset=ref[~masked[ref]]
        chosen |= masked[held]
        seen=np.isin(tr[held,1-axis],tr[subset,1-axis])
        valid=masked[held] & seen
        copies+=valid
        views.append((axis,subset,valid))
    union=int(chosen.sum())
    valid_count=int((copies>0).sum())
    if not union:return
    assert valid_count>0, 'No valid single-sided views'
    mass=.6*union/valid_count
    check=np.zeros(len(held))
    for axis,subset,valid in views:
        if not valid.any():continue
        q=held[valid]
        assert not np.isin(tr[q,axis],tr[subset,axis]).any()
        assert np.isin(tr[q,1-axis],tr[subset,1-axis]).all()
        weights=mass/copies[valid]
        check[valid]+=weights
        yield ('drug','target')[axis],subset,q,weights,dict(
            mixed_n=union,eligible=valid_count,overlap=int((copies==2).sum()),
            skipped=union-valid_count)
    np.testing.assert_allclose(check[copies>0],mass,rtol=1e-12)
    np.testing.assert_allclose(check.sum(),.6*union,rtol=1e-12)

def batches(tr,y,splits):
    """Every view of a query, including its ordinary copy, stays in its fold."""
    gen=np.random.default_rng(SEED)
    used=np.zeros(len(y),dtype=np.int8)
    for f,(ref,held) in enumerate(StratifiedKFold(splits,shuffle=True,random_state=SEED).split(tr,y),1):
        used[held]+=1
        yield f,'ordinary',ref,held,np.ones(len(held)),{}
        d,t=(np.unique(tr[ref,k]) for k in [0,1])
        hd=gen.choice(d,max(1,len(d)//4),replace=False)
        ht=gen.choice(t,max(1,len(t)//4),replace=False)
        for mode,sub,q,weights,counts in separated(tr,ref,held,hd,ht):
            yield f,mode,sub,q,weights,counts
    assert (used==1).all()

def check_mode(counts,mode):
    if mode=='drug':
        assert (counts[:,0]==0).all() and (counts[:,1]>0).all()
    elif mode=='target':
        assert (counts[:,1]==0).all() and (counts[:,0]>0).all()
    else:assert mode=='ordinary'

class ReferenceKernels:
    """Only training sequences enter the in-memory cache. Fit trigram vocabulary on each reference.
    Norms/similarities for known-known entries are independent of absent tokens.
    """
    def __init__(self,k,seqs=None):
        self.k=k
        if seqs is None:
            self.counts=None
            return
        assert len(k[0])==len(seqs)
        self.counts=CountVectorizer(analyzer='char',ngram_range=(3,3),lowercase=False).fit_transform(seqs)
        self.tri=cosine_similarity(self.counts)
    def kernel(self,ref):
        if self.counts is None:return self.k
        ids=np.unique(ref[:,1])
        if len(ids)==len(self.k[0]):return self.k
        present=self.counts[ids].getnnz(axis=0)>0
        if present.all():return self.k
        missing=np.setdiff1d(np.arange(len(self.k[0])),ids)
        c=self.counts[:,present]
        block=cosine_similarity(c[missing],c)
        z=self.k[0].copy()
        z[missing,:]+=.65*(block-self.tri[missing,:])
        z[:,missing]=z[missing,:].T
        return z,None,None,self.k[3]

def verify(tr,q,x,masked=False):
    assert len(x)==len(q) and np.isfinite(x[:,17:]).all() and x.shape[1]==29
    for a in (0,1):
        n=np.bincount(tr[:,a],minlength=int(q[:,a].max())+1)
        np.testing.assert_array_equal(x[:,17+a],n[q[:,a]])
    missing=(x[:,17:19]==0).any(1)
    assert np.isnan(x[missing,:17]).all() and np.isfinite(x[~missing,:17]).all()
    if masked:assert missing.all()
def descriptors(tr,y,q,chem,k):
    assert len(y)==len(tr)
    x=shared.design(tr,y,q,chem,k,('supported',))['supported']
    verify(tr,q,x)
    return x

def transfer6(tr,y,q,chem,k):
    """Only reference counts, two directional KRR estimates and two local votes.
    Used with the appropriate historical descriptors in a joint scorer.
    """
    i,j=q.T
    seq=k[0]
    a=np.full((len(chem),len(seq)),np.nan)
    a[tuple(tr.T)]=y
    assert np.isnan(a[i,j]).all()
    mask=np.isfinite(a)
    assert mask.sum()==len(tr)
    u,ds=shared.transfer(chem,mask.any(1))
    diag=np.sqrt(np.maximum(seq.diagonal(),1e-12))
    seq=seq/diag[:,None]/diag[None,:]
    v,ts=shared.transfer(seq,mask.any(0))
    out=[mask.sum(1)[i],mask.sum(0)[j]]
    df=shared.axial(a[:,ts],chem)
    tf=shared.axial(a[ds].T,seq)
    for d,t in zip(df,tf):
        # Gather directly on known sides. Expand only rows with unseen endpoints.
        td=np.searchsorted(ts,j)
        dd=np.searchsorted(ds,i)
        seen_t=np.isin(j,ts)
        seen_d=np.isin(i,ds)
        dr=np.empty(len(q))
        tg=np.empty(len(q))
        dr[seen_t]=d[i[seen_t],td[seen_t]]
        tg[seen_d]=t[j[seen_d],dd[seen_d]]
        for selected,proj,vals,entity,other,ans in (
                (~seen_t,v,d,j,i,dr),(~seen_d,u,t,i,j,tg)):
            if selected.any():
                for block in np.array_split(np.flatnonzero(selected),1+selected.sum()//256):
                    part=proj[entity[block]]
                    if hasattr(part,'toarray'):part=part.toarray()
                    ans[block]=np.einsum('ij,ij->i',part,vals[other[block]])
        out.extend((dr,tg))
    x=np.column_stack(out)
    assert np.isfinite(x).all()
    return x

def joint23(tr,y,q,chem,k):
    """Compute the same joint base columns as descriptors, skipping unused selectivity."""
    transfer=transfer6(tr,y,q,chem,k)
    if (transfer[:,:2]>0).all(axis=1).any():
        observed,old=shared.history(tr,y,q,(len(chem),len(k[0])),chem)
        assert np.isnan(observed[tuple(q.T)]).all()
    else:
        old=np.full((len(q),17),np.nan)
    return np.column_stack([old,transfer])

def base_model(x,y,w):
    # Native HGB missing-value routing for cold pairs. Never fill in unknown history.
    assert x.shape==(len(y),23) and np.isfinite(x[:,17:]).all()
    missing=(x[:,17:19]==0).any(1)
    assert np.isnan(x[missing,:17]).all() and np.isfinite(x[~missing,:17]).all()
    assert np.all(w>0) and np.isfinite(w).all()
    return HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15,learning_rate=.06,
          l2_regularization=4,early_stopping=False,random_state=SEED).fit(x,y,sample_weight=w)

def offset_model(tr,y,chem,K,audit):
    """Reconstruct all 23 columns inside each subfold. No query labels enter the offset."""
    data=[]
    for fold,mode,r,q,w,info in batches(tr,y,3):
        assert not np.intersect1d(r,q).size
        z=joint23(tr[r],y[r],tr[q],chem,K.kernel(tr[r]))
        check_mode(z[:,17:19],mode)
        audit.append(dict(inner=fold,mode=mode,query=len(q),weight=float(w.sum()),**info))
        data.append((z,y[q],w))
    return base_model(*(np.concatenate(v) for v in zip(*data)))

def selectivity_inputs(x,offset):
    active=x[:,17]>0
    # Keep C's previous inputs and tree seeds. Historical information now
    # enters the selectivity correction through the joint logit alone.
    return active,np.column_stack([x[active,17:],offset[active]])

class JointDTI:
    """One base estimator for all visibility states and one gated correction."""
    def fit(self,tr,y,chem,k,seqs,report):
        K=ReferenceKernels(k,seqs)
        data=[]
        self.audit=[]
        ordinary=0
        for fold,mode,ref,q,w,info in batches(tr,y,4):
            assert not np.intersect1d(ref,q).size
            report('train_descriptors',inner=fold,mask=mode)
            if mode=='ordinary':ordinary+=len(q)
            # Unseen drugs have no direct selectivity adjustment.
            if mode=='drug':
                x=np.zeros((len(q),29))
                x[:,:17]=np.nan
                x[:,17:23]=transfer6(tr[ref],y[ref],tr[q],chem,K.kernel(tr[ref]))
            else:
                x=descriptors(tr[ref],y[ref],tr[q],chem,K.kernel(tr[ref]))
            verify(tr[ref],tr[q],x,mode!='ordinary')
            check_mode(x[:,17:19],mode)
            need=x[:,17]>0
            offset=np.zeros(len(q))
            nested=[]
            if need.any():
                report('cross_fit_joint',inner=fold,mask=mode)
                # All fitting, including every history-dependent input to this
                # auxiliary model, excludes q and its augmented copies.
                base=offset_model(tr[ref],y[ref],chem,K,nested)
                offset[need]=base.decision_function(x[need,:23])
            self.audit.append(dict(inner=fold,masked=mode!='ordinary',mode=mode,reference=len(ref),query=len(q),
                weight=float(w.sum()),nested=nested,**info,
                reference_sha=hashlib.sha256(ref.astype('<i8').tobytes()).hexdigest(),
                query_sha=hashlib.sha256(q.astype('<i8').tobytes()).hexdigest(),
                offset_rows=int(need.sum()),intersection=0))
            data.append((x,y[q],w,offset))
        X,Y,W,F=(np.concatenate(v) for v in zip(*data))
        assert ordinary==len(y)
        report('fit_joint_base')
        self.base=base_model(X[:,:23],Y,W)
        report('fit_selectivity_correction')
        self.trees=[]
        active,features=selectivity_inputs(X,F)
        assert active.any() and features.shape[1]==13 and np.isfinite(features).all()
        z=F[active].copy()
        for stage in range(96):
            p=expit(z)
            h=np.maximum(p*(1-p),.025)
            tree=DecisionTreeRegressor(max_leaf_nodes=12,min_samples_leaf=40,random_state=SEED+2*stage+1)
            tree.fit(features,np.clip((Y[active]-p)/h,-10,10),sample_weight=W[active]*h)
            z+=.055*np.clip(tree.predict(features),-4,4)
            self.trees.append(tree)
        return self

    def predict(self,x):
        offset=self.base.decision_function(x[:,:23])
        z=offset.copy()
        active,features=selectivity_inputs(x,offset)
        if active.any():
            for tree in self.trees:
                z[active]+=.055*np.clip(tree.predict(features),-4,4)
        np.testing.assert_array_equal(z[~active],offset[~active])
        assert np.isfinite(z).all()
        return expit(z)

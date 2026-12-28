from common6 import *
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator
import sqlite3,gzip
from sklearn.metrics import average_precision_score
def digest(b):return hashlib.sha256(b).hexdigest()
def protein(ds,seq,k):
    if k=='komet':
        p=O/(ds+'_la.npz')
        assert sha(p)=={'davis_v1':'adc6fa2c53dd1bf1845ad508f582275be25e0e2c5b48550a14f8b58ecb370bb0',
        'kiba_v1':'5a64d95bf818c4dd1e6176e2bb000a3276976ff79459a98f283c92c3e10e06af'}[ds]
        s=sorted(seq)
    else:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'model'))
        from alignment import alignment_kernel
        return alignment_kernel(seq,A/'cache')
    with np.load(p) as z:
        assert str(z['sha'])==digest('\n'.join(s).encode())
        index={v:i for i,v in enumerate(s)}
        ix=[index[x] for x in seq]
        return z['gram'][np.ix_(ix,ix)]
def paired(tr,va,te,col):
    train=sorted(set(tr[col]))
    keys=train+sorted((set(va[col])|set(te[col]))-set(train))
    idx=dict(zip(keys,range(len(keys))))
    return keys,len(train),[x[col].map(idx).to_numpy(dtype=int) for x in [tr,va,te]]
def komet(ds,sm,seq,nd,nt,di,pi,tr,va,out):
    import torch
    sys.path.insert(0,str(U/'komet/komet'))
    import komet as ko
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    fp=ko.Morgan_FP(sm)
    # Original n_max limits both landmarks and centering to the training prefix.
    X=ko.Nystrom_X_cn(min(3000,nd),min(1000,nd),len(sm),fp,n_max=nd)
    K=torch.as_tensor(protein(ds,seq,'komet'),dtype=torch.float64)
    u,s,v=torch.svd(K[:nt,:nt])
    keep=s>s.max()*1e-12
    y=K[:,:nt]@(v[:,keep]/torch.sqrt(s[keep]))
    assert torch.allclose(y[:nt],u[:,keep]*torch.sqrt(s[keep]),atol=1e-5)
    y-=y[:nt].mean(0)
    Y=(y/torch.norm(y,dim=1)[:,None]).float()
    assert torch.isfinite(X).all() and torch.isfinite(Y).all()
    labels=torch.tensor(2*tr.Y.to_numpy('float32')-1)
    w,b,history=ko.SVM_bfgs(X[:nd],Y[:nt],labels,torch.from_numpy(di[0]),torch.from_numpy(pi[0]),1e-6,niter=50)
    assert np.isfinite(history).all()
    with torch.no_grad():
        torch.save(dict(w=w.detach(),b=b.detach(),history=history),out/'solver.pt')
        def predict(k):return (((Y@w)[pi[k]]*X[di[k]]).sum(1)+b).numpy()
        rec=dict(selection='fixed',criterion='hinge',validation_AP=float(average_precision_score(va.Y.to_numpy(int),predict(1))))
        frozen(out,rec)
        return predict(2),rec
GRID=[(50,.125,1.,.25,.5),(50,.5,.25,.25,.25),(100,.125,1.,.25,.5),(100,.5,.25,.25,.25)]
def nrlmf(ds,sm,seq,nd,nt,di,pi,tr,va,out):
    from adapted.nrlmf import NRLMF
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    fp=[gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in sm]
    drug=np.array([DataStructs.BulkTanimotoSimilarity(f,fp[:nd]) for f in fp])
    prot=protein(ds,seq,'unified')[:,:nt].astype(float)
    W=np.zeros((nd,nt))
    I=np.zeros_like(W)
    W[di[0],pi[0]]=1
    I[di[0],pi[0]]=tr.Y.to_numpy(float)
    assert W.sum()==len(tr)
    for i in (1,2):
        warm=(di[i]<nd)&(pi[i]<nt)
        assert not W[di[i][warm],pi[i][warm]].any()
    best=-1
    history=[]
    for r,reg,alpha,beta,lr in GRID:
        x=NRLMF(cfix=5,K1=5,K2=5,num_factors=r,theta=lr,lambda_d=reg,lambda_t=reg,alpha=alpha,beta=beta,max_iter=100)
        x.fix_model(W,I,drug[:nd],prot[:nt],seed=SEED)
        assert np.count_nonzero(x.intMat1)==len(tr)
        for name,sim,n,live in [('dsMat',drug,nd,x.train_drugs),('tsMat',prot,nt,x.train_targets)]:
            refs=sorted(live)
            cross=sim.copy()
            np.fill_diagonal(cross,0)
            # If all training similarities vanish, average the same five tied neighbors.
            empty=np.flatnonzero(cross[:,refs].max(1)==0)
            if len(empty):cross[np.ix_(empty,refs)]=1.
            setattr(x,name,cross)
        val=x.predict_scores(zip(di[1],pi[1]),5)
        score=float(average_precision_score(va.Y.to_numpy(int),val))
        history.append(dict(rank=r,reg=reg,alpha=alpha,beta=beta,lr=lr,validation_AP=score))
        if score>best:best,chosen,model=score,history[-1],x
        snap(out,stage='validation',candidates=len(history),best_AP=best)
    put(out/'candidates.json',history)
    np.savez(out/'factors.npz',U=model.U,V=model.V)
    frozen(out,chosen)
    return model.predict_scores(zip(di[2],pi[2]),5),chosen
def fit(m,ds,tr,va,te,out):
    sm,nd,di=paired(tr,va,te,'SMILES')
    seq,nt,pi=paired(tr,va,te,'Protein')
    assert max(di[0])<nd and max(pi[0])<nt
    return (komet if m=='Komet-inductive' else nrlmf)(ds,sm,seq,nd,nt,di,pi,tr,va,out)

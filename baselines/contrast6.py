"""Author ConPLex projections, training steps and scheduled margin with screened auxiliary pairs."""
from common6 import *
import torch
from adapted.coembed import SimpleCoembeddingNoSigmoid
from adapted.steps import step,contrastive_step
sys.path.insert(0,str(U/'ConPLex/conplex_dti/model'))
from margin import MarginScheduledLossFunction
from sklearn.metrics import average_precision_score
def arrays(ds):
    c=C
    meta=read(c/'chemistry.json')
    emb=read(c/'embeddings.json')['files']
    assert sha(c/'chemistry.npz')==meta['sha'] and sha(c/'indices.json')==meta['index_sha']
    idx=read(c/'indices.json')
    z=np.load(c/'chemistry.npz')
    x=torch.from_numpy(np.unpackbits(z['bits'],axis=1).astype('float32'))
    trip=torch.from_numpy(z['triples']).long()
    assert len(trip)==meta['aux_triplets']
    assert len(meta['kept_targets'])==13
    assert set(trip[:,0].tolist()).isdisjoint(idx['protein'].values())
    assert set(trip[:,1:].reshape(-1).tolist()).isdisjoint(idx['mol'].values())
    def vec(h):
        p=c/'features'/(h+'.npy')
        assert sha(p)==emb[h]
        return np.load(p,allow_pickle=False)
    y=torch.from_numpy(np.stack([vec(h) for h in idx['hashes']])).float()
    assert y.shape[1]==1024 and x.shape[1]==2048
    return idx,x,y,trip
def fit(m,ds,tr,va,te,out):
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    device=torch.device('cuda')
    idx,x,y,trip=arrays(ds)
    # Auxiliary molecule features are large. Gather only each requested batch on CPU.
    def pair(df):
        return torch.tensor(np.column_stack([df.SMILES.map(idx['mol']),df.Protein.map(idx['protein'])]),dtype=torch.long)
    train,val=pair(tr),pair(va)
    labels=tr.Y.to_numpy('float32')
    model=SimpleCoembeddingNoSigmoid().to(device)
    main,aux=[torch.optim.AdamW(model.parameters(),lr=lr) for lr in (1e-4,1e-5)]
    lr1,lr2=[torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt,T_0=10) for opt in (main,aux)]
    loss=torch.nn.BCELoss()
    margin=MarginScheduledLossFunction(M_0=.25,N_epoch=50,N_restart=10,update_fn='tanh_decay',dist_fn='sigmoid_cosine_distance')
    def infer(ids):
        with torch.no_grad():
            return torch.cat([model(x[q[:,0]].to(device),y[q[:,1]].to(device)).reshape(-1) for q in ids.split(1024)]).cpu().numpy()
    best=-1.
    for epoch in range(1,51):
        model.train()
        for i in torch.randperm(len(tr)).split(32):
            q=train[i]
            pred,lab=step(model,(x[q[:,0]],y[q[:,1]],labels[i.numpy()]),device)
            l=loss(pred.reshape(-1).clamp(0,1),lab)
            main.zero_grad()
            l.backward()
            main.step()
        lr1.step()
        for q in trip[torch.randperm(len(trip))].split(256):
            projected=contrastive_step(model,(y[q[:,0]],x[q[:,1]],x[q[:,2]]),device)
            l=margin(*projected)
            aux.zero_grad()
            l.backward()
            aux.step()
        margin.step()
        lr2.step()
        model.eval()
        ap=float(average_precision_score(va.Y.to_numpy(int),infer(val)))
        if ap>best:
            best=ap
            at=epoch
            torch.save(model.state_dict(),out/'best.pt')
        snap(out,stage='validation',epoch=epoch,best_AP=best,chosen_epoch=at)
        print(epoch,'AP',ap,flush=True)
    model.load_state_dict(torch.load(out/'best.pt',weights_only=True,map_location=device))
    model.eval()
    meta=dict(epoch=at,validation_AP=best,auxiliary_triplets=len(trip),weights=sha(out/'best.pt'))
    frozen(out,meta)
    return infer(pair(te)),meta

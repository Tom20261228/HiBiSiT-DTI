"""Target analogues for each drug, using local alignments and measured selectivity."""
import numpy as np
from scipy.linalg import solve


def target_evidence(y, chem, alignment, drug_projection, ds, queries, use_response):
    """All DTI evidence comes from y; unmeasured entries stay missing throughout."""
    i, j = queries.T
    mask = np.isfinite(y)
    ts = np.flatnonzero(mask.any(0))
    prior = np.nanmean(y)
    # Use training targets as landmarks. This gives a PSD ridge kernel even for
    # local alignments, whose raw score matrix need not be positive definite.
    landmarks = alignment[:,ts]**3
    landmarks /= np.maximum(np.linalg.norm(landmarks,axis=1,keepdims=True),1e-12)
    intrinsic = landmarks @ landmarks.T
    count = mask.sum(1)
    rates = (np.nansum(y,axis=1)+3*prior)/(count+3)
    center = np.nan_to_num((y-rates[:,None])/np.sqrt(rates[:,None]*(1-rates[:,None])))
    from scipy.sparse import csr_matrix
    csr=csr_matrix(center)
    pooled=(csr.T @ csr).toarray()
    n_features = 6 if use_response else 5
    # Predict for all targets of each measured drug, then transfer to novel drugs.
    out = np.empty((len(ds),y.shape[1],n_features))
    for pos,d in enumerate(ds):
        ref = np.flatnonzero(mask[d])
        labels = y[d,ref]
        sim = alignment[:,ref]
        # Relative similarities preserve evidence even for a distant query.
        w = np.exp((sim-sim.max(1,keepdims=True))/.075)
        peak_pos = sim[:,labels==1].max(1,initial=0.)
        peak_neg = sim[:,labels==0].max(1,initial=0.)
        cross = intrinsic[:,ref]
        def ridge(k):
            gram = k[ref].copy()
            gram.flat[::len(ref)+1] += .35
            return rates[d] + k @ solve(gram, labels-rates[d], assume_a="pos")
        out[pos,:,0] = ridge(cross)
        out[pos,:,1] = (w@labels+rates[d])/(w.sum(1)+1)
        out[pos,:,2] = peak_pos
        out[pos,:,3] = peak_neg
        out[pos,:,4] = peak_pos-peak_neg
        if use_response:
            # Do not let the query drug define the labels of its own target analogues.
            near = ds[ds!=d]
            near = near[np.argsort(-chem[d,near],kind="stable")[:24]]
            w_drug = chem[d,near]**2
            z = center[near]*np.sqrt(w_drug[:,None]/max(w_drug.sum(),1e-12))
            # Only the reference columns and diagonal enter the normalized kernel.
            a=center[d]
            denom=max(1,len(ds)-1)
            cross_z=(pooled[:,ref]-np.outer(a,a[ref]))/denom+z.T@z[:,ref]
            diag=(pooled.diagonal()-a*a)/denom+np.sum(z*z,axis=0)
            norm=np.sqrt(np.maximum(diag,0)+.15)
            response=cross_z/norm[:,None]/norm[None,ref]
            out[pos,:,5] = ridge((cross+response+cross*response)/3)
    return np.column_stack([(drug_projection@out[:,:,col])[i,j] for col in range(n_features)])

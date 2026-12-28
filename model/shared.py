import numpy as np
from scipy.linalg import solve
import history as history_features
SEED=20260912

def transfer(kernel, observed):
    # Conditional kernel mean. Use precisely known identity where measurements exist.
    known = np.flatnonzero(observed)
    k = np.maximum(kernel[:, known], 0)**6
    k /= np.maximum(k.sum(1, keepdims=True), 1e-12)
    k[known] = np.eye(len(known))
    return k, known


def axial(y, kernel):
    """For each column fit similarity ridge and a local weighted response on observed rows."""
    prior = np.nanmean(y)
    ridge = np.empty_like(y)
    vote = np.empty_like(y)
    for j, col in enumerate(y.T):
        ids = np.flatnonzero(np.isfinite(col))
        if not len(ids):
            ridge[:, j] = vote[:, j] = prior
            continue
        ref = col[ids]
        center = (ref.sum()+3*prior)/(len(ids)+3)
        cross = kernel[:, ids]
        gram = cross[ids].copy()
        gram.flat[::len(ids)+1] += .5
        ridge[:, j] = center + cross @ solve(gram, ref-center, assume_a="pos")
        weights = np.maximum(cross, 0)**6
        vote[:, j] = (weights@ref + center)/(weights.sum(1)+1)
    return ridge, vote


def history(pairs, labels, queries, shape, drug_kernel):
    # Compute v8's original history descriptors on the reference universe only.
    ds = np.unique(pairs[:, 0])
    ts = np.unique(pairs[:, 1])
    known = np.isin(queries[:, 0], ds) & np.isin(queries[:, 1], ts)
    part = np.column_stack([np.searchsorted(ds, pairs[:, 0]), np.searchsorted(ts, pairs[:, 1])])
    q = queries[known]
    old = np.full((len(queries), 17), np.nan)
    if len(q):
        ind = np.column_stack([np.searchsorted(ds, q[:, 0]), np.searchsorted(ts, q[:, 1])])
        old[known] = history_features.design(part, labels, ind, (len(ds), len(ts)), drug_kernel[np.ix_(ds, ds)])
    y = np.full(shape, np.nan)
    y[tuple(pairs.T)] = labels
    if np.isfinite(y[tuple(queries.T)]).any():
        raise ValueError("Query labels included in history")
    return y, old


def design(pairs, labels, queries, drug_kernel, kernels, variants=('supported',)):
    assert variants == ('supported',)
    seq = kernels[0]
    y, old = history(pairs, labels, queries, (len(drug_kernel),len(seq)), drug_kernel)
    i, j = queries.T
    observed = np.isfinite(y)
    drug_projection, ds = transfer(drug_kernel, observed.any(1))
    target_ids = np.flatnonzero(observed.any(0))
    drug_fit = axial(y[:, target_ids], drug_kernel)
    shared = np.column_stack([old, observed.sum(1)[i], observed.sum(0)[j]])
    result = {}
    extended = [name for name in variants if name in ("local", "local_response", "supported","pair_rank")]
    kernel_variants = list(dict.fromkeys("base" if name in extended else name for name in variants))
    for name in kernel_variants:
        # Positive semidefinite sums, same weights for every query and dataset.
        k = seq.copy()
        diag = np.sqrt(np.maximum(k.diagonal(), 1e-12))
        k = k/diag[:, None]/diag[None, :]
        target_projection, ts = transfer(k, observed.any(0))
        target_fit = axial(y[ds].T, k)
        values = [shared]
        for df, tf in zip(drug_fit, target_fit):
            values.extend([(df @ target_projection.T)[i, j],
                           (drug_projection @ tf.T)[i, j]])
        result[name] = np.column_stack(values)
    if extended:
        from target_evidence import target_evidence
        evidence = target_evidence(y, drug_kernel, kernels[3], drug_projection, ds, queries,
                                   use_response=any(name!="local" for name in extended))
        for name in extended:
            extra = evidence[:, :5] if name == "local" else evidence
            result[name] = np.column_stack([result["base"], extra])
    return {name: result[name] for name in variants}

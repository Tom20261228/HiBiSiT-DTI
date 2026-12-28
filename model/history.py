import numpy as np
from scipy.linalg import solve
import history_base as base

def target_features(mat, pairs, chem):
    """Use other target responses to change the drug kernel for each target."""
    assert np.isnan(mat[tuple(pairs.T)]).all()
    related = base.response_similarity(mat)
    np.fill_diagonal(related, 0)
    prior = np.nanmean(mat)
    rates = (np.nansum(mat, axis=0) + 5 * prior) / (np.isfinite(mat).sum(axis=0) + 5)
    centered = np.nan_to_num((mat - rates) / np.sqrt(rates * (1 - rates)))
    out = np.zeros((len(pairs), 3))
    for t in np.unique(pairs[:, 1]):
        where = np.flatnonzero(pairs[:, 1] == t)
        query = pairs[where, 0]
        refs = np.flatnonzero(np.isfinite(mat[:, t]))
        if not len(refs):
            out[where] = (prior, prior, 0)
            continue
        cols = np.argsort(-related[t], kind="stable")[:32]
        weights = related[t, cols]
        keep = weights > 0
        cols, weights = cols[keep], weights[keep]
        profile = centered[:, cols] * np.sqrt(weights / max(weights.sum(), 1e-12))
        norm = np.einsum("ij,ij->i", profile, profile)

        def kernels(left):
            distances = norm[left, None] + norm[refs] - 2 * profile[left] @ profile[refs].T
            context = np.exp(-0.5 * np.maximum(distances, 0))
            structure = chem[np.ix_(left, refs)]
            joint = structure * context
            return (structure + context + joint) / 3, joint

        reference_kernel, _ = kernels(refs)
        reference_kernel.flat[::len(refs) + 1] += 0.5
        labels = mat[refs, t]
        alpha = solve(reference_kernel, labels - rates[t], assume_a="pos")
        prediction_kernel, joint = kernels(query)
        ridge = rates[t] + prediction_kernel @ alpha
        # Retrieve structurally similar drugs with matching response on related targets.
        for i, pos in enumerate(where):
            vote, mass, _ = base.neighbor_features(labels, joint[i], rates[t])
            out[pos] = (ridge[i], vote, mass)
    return out


def design(observed_pairs, labels, queries, shape, chem):
    mat = np.full(shape, np.nan)
    mat[tuple(observed_pairs.T)] = labels
    common = base.features(mat, queries, chem)
    extra = target_features(mat, queries, chem)
    return np.column_stack((common, extra))

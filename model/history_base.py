import numpy as np
SEED = 20260912

def response_similarity(y):
    observed = np.isfinite(y).astype(float)
    values = np.nan_to_num(y)
    overlap = observed.T @ observed
    sums = values.T @ observed
    denominator = np.maximum(overlap, 1)
    variance = np.maximum(sums - sums**2 / denominator, 0)
    covariance = values.T @ values - sums * sums.T / denominator
    corr = covariance / np.maximum(np.sqrt(variance * variance.T), 1e-8)
    return np.clip(corr, 0, 1) * overlap / (overlap + 20)


def fit_factors(y):
    """Bias-adjusted alternating ridge regression over observed entries only."""
    mask = np.isfinite(y)
    values = np.nan_to_num(y)
    prior = np.nanmean(y)
    drug_bias = np.zeros(len(y))
    target_bias = np.zeros(y.shape[1])
    drug_count, target_count = mask.sum(axis=1), mask.sum(axis=0)
    for _ in range(5):
        drug_bias = ((values - prior - target_bias) * mask).sum(axis=1) / (drug_count + 5)
        target_bias = ((values - prior - drug_bias[:, None]) * mask).sum(axis=0) / (target_count + 5)
    base = prior + drug_bias[:, None] + target_bias
    residual = values - base
    drug_entries = [np.flatnonzero(row) for row in mask]
    target_entries = [np.flatnonzero(col) for col in mask.T]
    rank = 24
    penalty = 1.5 * np.eye(rank)
    targets = np.random.default_rng(SEED).normal(0, 0.1, (y.shape[1], rank))
    drugs = np.zeros((len(y), rank))

    def update(out, other, indices, ratings):
        for i, js in enumerate(indices):
            x = other[js]
            out[i] = np.linalg.solve(x.T @ x + penalty, x.T @ ratings[i, js])

    for _ in range(12):
        update(drugs, targets, drug_entries, residual)
        update(targets, drugs, target_entries, residual.T)
    return base + drugs @ targets.T


def neighbor_features(labels, similarity, prior):
    keep = np.flatnonzero(np.isfinite(labels) & (similarity > 0))
    if len(keep) > 12:
        keep = keep[np.argsort(-similarity[keep], kind="stable")[:12]]
    weights = similarity[keep] ** 3
    mass = weights.sum()
    vote = weights @ labels[keep]
    return [(vote + prior) / (mass + 1), mass, similarity[keep].max(initial=0)]


def features(observed, pairs, chem):
    i, j = pairs.T
    assert np.isnan(observed[i, j]).all(), "A prediction cell has been used for fitting"
    targets = response_similarity(observed)
    drugs = response_similarity(observed.T)
    factor = fit_factors(observed)
    prior = np.nanmean(observed)
    counts_d = np.isfinite(observed).sum(axis=1)
    counts_t = np.isfinite(observed).sum(axis=0)
    rates_d = (np.nansum(observed, axis=1) + 5 * prior) / (counts_d + 5)
    rates_t = (np.nansum(observed, axis=0) + 5 * prior) / (counts_t + 5)
    rows = []
    for d, t in pairs:
        row = [factor[d, t], rates_d[d], rates_t[t], counts_d[d], counts_t[t]]
        row.extend(neighbor_features(observed[:, t], chem[d], prior))
        row.extend(neighbor_features(observed[d], targets[t], prior))
        row.extend(neighbor_features(observed[:, t], drugs[d], prior))
        rows.append(row)
    return np.array(rows)

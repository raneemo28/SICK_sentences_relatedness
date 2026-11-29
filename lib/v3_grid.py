"""Weight grid construction and chunked grid search for the v3 experiments."""
import numpy as np
import pandas as pd


def weight_grid(n, steps):
    """All weight vectors (multiples of 1/steps) of length n that sum to 1."""
    out = []

    def rec(prefix, left, slots):
        if slots == 1:
            out.append(prefix + [left])
            return
        for i in range(left + 1):
            rec(prefix + [i], left - i, slots - 1)

    rec([], steps, n)
    return np.array(out) / steps


def grid_search_weights(Zs, ys, sim_cols, adj_cols, step, adj_values,
                        keep=200, chunk_rows=400_000):
    """Exhaustive grid over similarity weights and adjustment coefficients.

    The similarity weights are multiples of ``step`` that sum to 1; each
    adjustment is tried at every value in ``adj_values``.  The correlation of a
    weighted sum with the gold score is computed exactly from the feature
    covariance matrix (same numbers as trying the combinations one by one, only
    faster).  Returns ``(best, results, n_combinations)`` where ``best`` holds
    the top weights/adjustments and their Pearson correlation.
    """
    W = weight_grid(len(sim_cols), int(round(1 / step)))
    adj = np.array(np.meshgrid(*[adj_values] * len(adj_cols), indexing='ij')).reshape(len(adj_cols), -1).T
    F = Zs[sim_cols + adj_cols].values.astype(float)
    Fc, yc = F - F.mean(axis=0), ys - ys.mean()
    n = len(ys)
    cov_fy = Fc.T @ yc / n
    S = Fc.T @ Fc / n
    sd = yc.std()
    rows_per = max(1, chunk_rows // len(adj))
    top_C, top_r = [], []
    for start in range(0, len(W), rows_per):
        Wc = W[start:start + rows_per]
        C = np.hstack([np.repeat(Wc, len(adj), axis=0), np.tile(adj, (len(Wc), 1))])
        num = C @ cov_fy
        var = ((C @ S) * C).sum(axis=1)
        den = np.sqrt(np.maximum(var, 0.0)) * sd
        r = np.where(den > 1e-12, num / np.maximum(den, 1e-12), -np.inf)
        k = min(keep, len(r))
        idx = np.argpartition(-r, k - 1)[:k]
        top_C.append(C[idx])
        top_r.append(r[idx])
    C, r = np.vstack(top_C), np.concatenate(top_r)
    order = np.argsort(-r, kind='stable')[:keep]
    results = pd.DataFrame(C[order], columns=sim_cols + adj_cols)
    results['pearson'] = r[order]
    best = {'w': C[order[0], :len(sim_cols)].astype(float),
            'adj': C[order[0], len(sim_cols):].astype(float),
            'pearson': float(r[order[0]])}
    return best, results, len(W) * len(adj)
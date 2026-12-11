"""Canonical weight search + calibration.

One covariance-exact implementation of the weight grid search used by the
v1/v2 and v3 experiments.

The score is linear in the features, so its Pearson correlation with the gold
scores is computed exactly from the feature covariance matrix instead of
materialising one score vector per combination — same numbers as the plain
for-loop, much faster.  ``search_weights`` keeps the v3 (chunked, top-k)
semantics; pass ``keep=None`` for the v1 behaviour (full sorted results).
The v1/v2 and v3 modules delegate here with their previous signatures/returns.
"""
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


def search_weights(Zs, ys, sim_cols, adj_cols, step, adj_values,
                   keep=200, chunk_rows=400_000):
    """Exhaustive grid over similarity weights and adjustment coefficients.

    Returns ``(best, results, n_combinations)`` where ``best`` holds the top
    weights/adjustments (numpy arrays) and their Pearson correlation, and
    ``results`` is sorted by Pearson descending.  ``keep=None`` returns every
    combination (v1 semantics).
    """
    ys = np.asarray(ys, float)
    W = weight_grid(len(sim_cols), int(round(1 / step)))
    adj = np.array(np.meshgrid(*[adj_values] * len(adj_cols), indexing='ij')).reshape(len(adj_cols), -1).T
    F = Zs[sim_cols + adj_cols].values.astype(float)
    Fc, yc = F - F.mean(axis=0), ys - ys.mean()
    n = len(ys)
    cov_fy = Fc.T @ yc / n
    S = Fc.T @ Fc / n
    sd = yc.std()
    rows_per = max(1, chunk_rows // len(adj))
    k_want = len(W) * len(adj) if keep is None else keep
    top_C, top_r = [], []
    for start in range(0, len(W), rows_per):
        Wc = W[start:start + rows_per]
        C = np.hstack([np.repeat(Wc, len(adj), axis=0), np.tile(adj, (len(Wc), 1))])
        num = C @ cov_fy
        var = ((C @ S) * C).sum(axis=1)
        den = np.sqrt(np.maximum(var, 0.0)) * sd
        r = np.where(den > 1e-12, num / np.maximum(den, 1e-12), -np.inf)
        k = min(k_want, len(r))
        idx = np.argpartition(-r, k - 1)[:k]
        top_C.append(C[idx])
        top_r.append(r[idx])
    C, r = np.vstack(top_C), np.concatenate(top_r)
    order = np.argsort(-r, kind='stable')[:k_want]
    results = pd.DataFrame(C[order], columns=list(sim_cols) + list(adj_cols))
    results['pearson'] = r[order]
    best = {'w': C[order[0], :len(sim_cols)].astype(float),
            'adj': C[order[0], len(sim_cols):].astype(float),
            'pearson': float(r[order[0]])}
    return best, results, len(W) * len(adj)


def calibrate_linear(score, y, a_values=np.arange(1.0, 10.01, 0.25),
                     b_values=np.arange(-3.0, 3.01, 0.25)):
    """Map a raw score to the 1-5 scale as clip(b + a*score), lowest RMSE."""
    score = np.asarray(score, float)
    y = np.asarray(y, float)
    best = {"rmse": np.inf}
    for a in a_values:
        for b in b_values:
            rmse = np.sqrt(np.mean((np.clip(b + a * score, 1, 5) - y) ** 2))
            if rmse < best["rmse"]:
                best = {"a": float(a), "b": float(b), "rmse": float(rmse)}
    return best


def grid_search_weights(X, y, step=0.1,
                        adj_values=(-0.2, -0.1, 0.0, 0.1, 0.2),
                        sim_cols=None, adj_cols=None):
    """v1/v2 signature: returns (best_dict with lists, full sorted results)."""
    from .constants import ADJ_COLS, SIM_COLS
    sim_cols = list(SIM_COLS if sim_cols is None else sim_cols)
    adj_cols = list(ADJ_COLS if adj_cols is None else adj_cols)
    best, results, _ = search_weights(X, y, sim_cols, adj_cols, step,
                                      adj_values, keep=None)
    best = {"w": [float(v) for v in best['w']],
            "adj": [float(v) for v in best['adj']],
            "pearson": float(best['pearson'])}
    return best, results


grid_search_calibration = calibrate_linear

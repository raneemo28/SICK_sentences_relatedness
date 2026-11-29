"""Grid search over similarity weights and adjustment coefficients.

Scores every weight vector (multiples of ``step``, sum 1) with every adjustment
pair by Pearson correlation with the gold scores.  The score is linear in the
features, so its correlation with y is computed exactly from the feature
covariance matrix instead of materialising one score vector per combination --
same result as a plain for-loop, much faster.
"""
import itertools

import numpy as np
import pandas as pd

from .constants import ADJ_COLS, SIM_COLS


def _compositions(total, parts):
    """All ways to write `total` as an ordered sum of `parts` integers >= 0."""
    for bars in itertools.combinations(range(total + parts - 1), parts - 1):
        prev, comp = -1, []
        for b in bars:
            comp.append(b - prev - 1)
            prev = b
        comp.append(total + parts - 2 - prev)
        yield comp


def grid_search_weights(X, y, step=0.1,
                        adj_values=(-0.2, -0.1, 0.0, 0.1, 0.2),
                        sim_cols=SIM_COLS, adj_cols=ADJ_COLS):
    """Try every weight vector with every adjustment pair; score by Pearson.

    Returns (best_dict, results_dataframe sorted by Pearson).
    """
    units = round(1 / step)
    W = np.array(list(_compositions(units, len(sim_cols))), dtype=float) / units
    A = np.array(list(itertools.product(adj_values, repeat=len(adj_cols))),
                 dtype=float)
    coefs = np.hstack([np.repeat(W, len(A), axis=0), np.tile(A, (len(W), 1))])

    F = X[list(sim_cols) + list(adj_cols)].to_numpy(float)
    y = np.asarray(y, float)
    Fc, yc = F - F.mean(0), y - y.mean()
    n = len(y)
    cov_fy = Fc.T @ yc / (n - 1)
    cov_ff = Fc.T @ Fc / (n - 1)
    var_y = yc @ yc / (n - 1)
    var_s = np.einsum("ij,jk,ik->i", coefs, cov_ff, coefs)
    with np.errstate(divide="ignore", invalid="ignore"):
        pearson = (coefs @ cov_fy) / np.sqrt(var_s * var_y)
    pearson = np.where(np.isfinite(pearson), pearson, -np.inf)

    results = pd.DataFrame(coefs, columns=list(sim_cols) + list(adj_cols))
    results["pearson"] = pearson
    results = results.sort_values("pearson", ascending=False).reset_index(drop=True)
    top = results.iloc[0]
    best = {"w": [float(top[c]) for c in sim_cols],
            "adj": [float(top[c]) for c in adj_cols],
            "pearson": float(top["pearson"])}
    return best, results

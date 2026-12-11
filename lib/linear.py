"""Learned linear models on the v3b feature pool (v4a).

The v1-v3 notebooks chose feature weights with a for-loop grid search.  Here the
weights are learned by least squares instead (plain linear regression, ridge)
so the two can be compared on the same features.  A gradient-boosting model is
included only as a reference point for what a non-linear learner can do with
the same table.

Every free choice (ridge penalty, boosting settings) is made on TRIAL after
fitting on TRAIN.  The chosen model is then refitted on TRAIN+TRIAL.
"""
import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge

from .metrics import pearson, rmse

RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 30.0, 100.0, 300.0, 1000.0)


def zscore_params(X, mask):
    """Column means and standard deviations on the rows selected by ``mask``."""
    mean = X.loc[mask].mean()
    std = X.loc[mask].std(ddof=0).replace(0, 1.0)
    return mean, std


def zscore(X, mean, std):
    return (X - mean) / std


def make_linear(alpha):
    """Ordinary least squares for alpha == 0, ridge otherwise."""
    return LinearRegression() if alpha == 0 else Ridge(alpha=alpha)


def predict_scale(model, Z, cols):
    """Predictions clipped to the 1-5 relatedness scale."""
    return np.clip(model.predict(Z[cols].values), 1.0, 5.0)


def choose_ridge_alpha(Z, y, fit_mask, trial_mask, cols, alphas=RIDGE_ALPHAS):
    """Fit each penalty on TRAIN, score it on TRIAL.  Returns (best_alpha, table).

    The table includes alpha = 0 (plain linear regression).  Ties go to the
    stronger penalty (the simpler model).
    """
    rows = []
    for a in (0.0,) + tuple(alphas):
        m = make_linear(a).fit(Z.loc[fit_mask, cols].values, y[fit_mask])
        p = predict_scale(m, Z.loc[trial_mask], cols)
        rows.append({'alpha': a, 'trial_rmse': rmse(p, y[trial_mask]),
                     'trial_pearson': pearson(p, y[trial_mask])})
    table = pd.DataFrame(rows)
    best_rmse = table.trial_rmse.min()
    best_alpha = float(table[table.trial_rmse <= best_rmse + 1e-12].alpha.max())
    return best_alpha, table


def fit_linear(Z, y, train_mask, cols, alpha):
    """Final fit on TRAIN+TRIAL."""
    return make_linear(alpha).fit(Z.loc[train_mask, cols].values, y[train_mask])


def coefficient_table(model, cols):
    """Coefficients on the z-scored scale (one row per feature) plus intercept."""
    out = pd.DataFrame({'feature': list(cols), 'coef': np.asarray(model.coef_, float)})
    out = out.reindex(out.coef.abs().sort_values(ascending=False).index).reset_index(drop=True)
    return out, float(model.intercept_)


def choose_boosting(X, y, fit_mask, trial_mask, cols,
                    depths=(2, 3, None), rates=(0.03, 0.1), iters=(100, 300),
                    random_state=0):
    """Small for-loop search over boosting settings, scored on TRIAL.

    Returns (best_params, table).  Raw (unscaled) features are fine for trees.
    """
    rows = []
    for depth, lr, n_iter in itertools.product(depths, rates, iters):
        m = HistGradientBoostingRegressor(max_depth=depth, learning_rate=lr, max_iter=n_iter,
                                          min_samples_leaf=20, random_state=random_state)
        m.fit(X.loc[fit_mask, cols].values, y[fit_mask])
        p = np.clip(m.predict(X.loc[trial_mask, cols].values), 1.0, 5.0)
        rows.append({'max_depth': depth, 'learning_rate': lr, 'max_iter': n_iter,
                     'trial_rmse': rmse(p, y[trial_mask]),
                     'trial_pearson': pearson(p, y[trial_mask])})
    table = pd.DataFrame(rows)
    top = table.sort_values('trial_rmse', kind='stable').iloc[0]
    depth = None if pd.isna(top.max_depth) else int(top.max_depth)
    best = {'max_depth': depth, 'learning_rate': float(top.learning_rate),
            'max_iter': int(top.max_iter)}
    return best, table


def fit_boosting(X, y, train_mask, cols, params, random_state=0):
    m = HistGradientBoostingRegressor(min_samples_leaf=20, random_state=random_state, **params)
    return m.fit(X.loc[train_mask, cols].values, y[train_mask])

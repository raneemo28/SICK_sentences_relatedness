"""Canonical evaluation metrics (single implementation).

Replaces the split personality of ``lib/evaluate.py`` (numpy ``corrcoef`` for
``pearson`` but scipy inside ``evaluate``).  ``pearson``/``spearman``/``rmse``
keep their previous formulas; the one deliberate hardening is the
constant-input policy: a constant vector has undefined correlation, which the
old code propagated as NaN into selection loops.  ``pearson``/``spearman`` now
return 0.0 when either side is constant.  On non-degenerate inputs the values
are identical to before.
"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def pearson(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x.std() == 0 or y.std() == 0:
        return 0.0
    return pearson(pd.Series(x).rank(), pd.Series(y).rank())


def rmse(x, y):
    return float(np.sqrt(np.mean((np.asarray(x, float) - np.asarray(y, float)) ** 2)))


def evaluate(pred, y, baseline_value):
    """Pearson/Spearman/RMSE of ``pred`` vs gold ``y``, plus a constant baseline RMSE."""
    pred = np.asarray(pred, float)
    y = np.asarray(y, float)
    return {
        "pearson": float(pearsonr(pred, y)[0]),
        "spearman": float(spearmanr(pred, y)[0]),
        "rmse": rmse(pred, y),
        "baseline_rmse": rmse(np.full(len(y), baseline_value), y),
    }


def worst_errors(df_test, k=3):
    """Largest over- and under-predictions (predicted - gold)."""
    err = df_test.predicted - df_test.relatedness_score
    cols = ["sentence_A", "sentence_B", "relatedness_score", "predicted"]
    return df_test.loc[err.nlargest(k).index, cols], df_test.loc[err.nsmallest(k).index, cols]

"""Evaluate predictions against gold scores."""
from scipy.stats import pearsonr, spearmanr
import numpy as np
import pandas as pd


def pearson(x, y):
    return float(np.corrcoef(np.asarray(x, float), np.asarray(y, float))[0, 1])


def spearman(x, y):
    return pearson(pd.Series(np.asarray(x, float)).rank(),
                   pd.Series(np.asarray(y, float)).rank())


def rmse(x, y):
    return float(np.sqrt(np.mean((np.asarray(x, float) - np.asarray(y, float)) ** 2)))


def evaluate(pred, y, baseline_value):
    rmse = lambda p: float(np.sqrt(np.mean((p - y) ** 2)))
    return {
        "pearson": pearsonr(pred, y)[0],
        "spearman": spearmanr(pred, y)[0],
        "rmse": rmse(pred),
        "baseline_rmse": rmse(np.full(len(y), baseline_value)),
    }

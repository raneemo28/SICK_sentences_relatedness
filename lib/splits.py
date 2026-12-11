"""SICK split indices/masks — one derivation for every notebook.

Protocol used by all versions: TRAIN (fit) → TRIAL (every free choice) →
TRAIN+TRIAL (refit) → TEST (read once).  Notebooks previously re-derived these
index arrays by hand (v4) or used coarse boolean masks (v1–v3); ``sick_splits``
returns both forms so new code has one source of truth.
"""
from collections import namedtuple

import numpy as np

Splits = namedtuple('Splits', ['fit_idx', 'trial_idx', 'train_idx', 'test_idx',
                                'fit_mask', 'trial_mask', 'train_mask', 'test_mask'])


def sick_splits(df):
    """Index arrays and boolean masks for the TRAIN/TRIAL/TEST protocol."""
    fit_mask = (df.SemEval_set == 'TRAIN').values
    trial_mask = (df.SemEval_set == 'TRIAL').values
    test_mask = (df.SemEval_set == 'TEST').values
    return Splits(
        fit_idx=np.flatnonzero(fit_mask),
        trial_idx=np.flatnonzero(trial_mask),
        train_idx=np.flatnonzero(fit_mask | trial_mask),
        test_idx=np.flatnonzero(test_mask),
        fit_mask=fit_mask,
        trial_mask=trial_mask,
        train_mask=fit_mask | trial_mask,
        test_mask=test_mask,
    )


def train_test_masks(df):
    """Coarse (TRAIN+TRIAL, TEST) boolean masks — the v1/v2 form."""
    train = (df.SemEval_set != 'TEST').values
    return train, ~train

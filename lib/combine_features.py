"""Combine similarity and adjustment features into a raw score."""
import numpy as np

from .constants import ADJ_COLS, SIM_COLS


def combine_features(X, w, adj, sim_cols=SIM_COLS, adj_cols=ADJ_COLS):
    """Raw relatedness score: weighted similarity + adjustments."""
    return X[sim_cols].values @ np.asarray(w) + X[adj_cols].values @ np.asarray(adj)

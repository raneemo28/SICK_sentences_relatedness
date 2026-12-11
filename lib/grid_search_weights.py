"""Grid search over similarity weights (canonical home: ``lib/search.py``).

v1/v2 signature kept: returns ``(best_dict, results)`` with ``w``/
``adj`` as plain lists and the full sorted results table.
"""
from .constants import ADJ_COLS, SIM_COLS
from .search import search_weights


def grid_search_weights(X, y, step=0.1,
                        adj_values=(-0.2, -0.1, 0.0, 0.1, 0.2),
                        sim_cols=SIM_COLS, adj_cols=ADJ_COLS):
    """Try every weight vector with every adjustment pair; score by Pearson.

    Returns (best_dict, results_dataframe sorted by Pearson).
    """
    best, results, _ = search_weights(X, y, list(sim_cols), list(adj_cols), step,
                                      adj_values, keep=None)
    best = {"w": [float(v) for v in best['w']],
            "adj": [float(v) for v in best['adj']],
            "pearson": float(best['pearson'])}
    return best, results

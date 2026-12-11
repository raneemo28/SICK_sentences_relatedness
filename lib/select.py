"""Greedy forward selection and candidate-extension search (v3b / v3c)."""
import numpy as np
import pandas as pd

from .metrics import pearson, rmse

LABEL_ORDER = ('CONTRADICTION', 'ENTAILMENT', 'NEUTRAL')


def per_label_table(pred, mask, name, labels, y, order=LABEL_ORDER, all_label='ALL'):
    """Per-label Pearson / RMSE / MAE of ``pred`` on the rows selected by ``mask``.

    One row per label in ``order`` plus an ``all_label`` row over the whole mask.
    """
    pred = np.asarray(pred, float)
    y = np.asarray(y, float)
    mask = np.asarray(mask, bool)
    rows = []
    for lab in list(order) + [all_label]:
        m = mask & ((labels == lab) if lab != all_label else np.ones(len(y), bool))
        rows.append({'model': name, 'label': lab, 'pairs': int(m.sum()),
                     'pearson': pearson(pred[m], y[m]), 'rmse': rmse(pred[m], y[m]),
                     'mae': float(np.mean(np.abs(pred[m] - y[m])))})
    return pd.DataFrame(rows)


def greedy_select(Zs, ys, candidates, k_max=6,
                  mix_grid=np.round(np.arange(0.1, 0.91, 0.1), 1), min_gain=0.001):
    """Narrow the feature pool by greedy forward selection on training Pearson.

    Starts from the feature with the best single training correlation, then each
    round adds the (feature, mixing weight ``t``) that most improves the
    correlation of ``(1 - t) * current + t * feature`` on z-scored values.  Stops
    after ``k_max`` features or when the gain is below ``min_gain``.
    """
    def r_of(s):
        return float(np.corrcoef(s, ys)[0, 1])

    single = {c: r_of(Zs[c].values) for c in candidates}
    first = max(single, key=single.get)
    chosen, score, current = [first], Zs[first].values.copy(), single[first]
    trace = [{'step': 1, 'added': first, 'mix_t': 1.0, 'train_pearson': current}]
    while len(chosen) < k_max:
        best_move = None
        for c in candidates:
            if c in chosen:
                continue
            zc = Zs[c].values
            for t in mix_grid:
                r = r_of((1 - t) * score + t * zc)
                if best_move is None or r > best_move[0]:
                    best_move = (r, c, float(t))
        if best_move is None or best_move[0] - current < min_gain:
            break
        r, c, t = best_move
        score = (1 - t) * score + t * Zs[c].values
        score = (score - score.mean()) / score.std()
        chosen.append(c)
        current = r
        trace.append({'step': len(chosen), 'added': c, 'mix_t': t, 'train_pearson': r})
    return chosen, pd.DataFrame(trace)


def fit_extension(score, Zc_fit, ys, candidates, coef_grid, min_gain=0.001):
    """Greedy for-loop grid search: add candidate columns to a base score.

    Each step adds the one candidate column and coefficient that most raises the
    Pearson correlation of ``score`` with ``ys``; stops when the gain is below
    ``min_gain``.  Returns ``{candidate: coefficient}`` on the z-scored scale.
    """
    coefs, left = {}, list(candidates)
    current = float(np.corrcoef(score, ys)[0, 1])
    while left:
        best_move = None
        for name in left:
            col = Zc_fit[name].values
            for c in coef_grid:
                if c == 0:
                    continue
                r = float(np.corrcoef(score + c * col, ys)[0, 1])
                if best_move is None or r > best_move[0]:
                    best_move = (r, name, float(c))
        if best_move is None or best_move[0] - current < min_gain:
            break
        r, name, c = best_move
        score = score + c * Zc_fit[name].values
        coefs[name] = c
        current = r
        left.remove(name)
    return coefs
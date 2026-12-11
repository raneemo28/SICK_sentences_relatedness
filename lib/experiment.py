"""Small experiment helpers shared by the notebooks (saving artefacts)."""
import json
from pathlib import Path

import numpy as np


def full_vector(n, idx, values):
    """Length-``n`` vector with ``values`` placed at ``idx`` (zeros elsewhere)."""
    out = np.zeros(n)
    out[np.asarray(idx)] = values
    return out


def save_test_predictions(df, test_idx, preds, path):
    """Write TEST predictions CSV: gold columns plus one column per model in ``preds``."""
    out = df.loc[test_idx, ['pair_ID', 'sentence_A', 'sentence_B', 'relatedness_score']].copy()
    for name, pred in preds.items():
        out[name] = np.asarray(pred, float)
    out.to_csv(path, index=False)
    return out


def save_oof_npz(path, train_idx, test_idx, oof, test, config=None):
    """Save out-of-fold + TEST predictions, with a JSON config sidecar when given."""
    path = Path(path)
    np.savez(path, train_idx=np.asarray(train_idx), test_idx=np.asarray(test_idx),
             oof=np.asarray(oof, float), test=np.asarray(test, float))
    if config is not None:
        path.with_suffix('.config.json').write_text(json.dumps(config, default=str), encoding='utf-8')
    return path


def write_results_json(path, payload):
    """Write a results JSON summary (non-serialisable values stringified)."""
    Path(path).write_text(json.dumps(payload, indent=2, default=str), encoding='utf-8')
    return Path(path)

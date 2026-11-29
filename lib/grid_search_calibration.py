"""Grid search for linear calibration to 1-5 scale."""
import numpy as np


def grid_search_calibration(score, y,
                            a_values=np.arange(1.0, 10.01, 0.25),
                            b_values=np.arange(-3.0, 3.01, 0.25)):
    """Stage 2: map score to the 1-5 scale as clip(b + a*score), lowest RMSE."""
    best = {"rmse": np.inf}
    for a in a_values:
        for b in b_values:
            rmse = np.sqrt(np.mean((np.clip(b + a * score, 1, 5) - y) ** 2))
            if rmse < best["rmse"]:
                best = {"a": float(a), "b": float(b), "rmse": float(rmse)}
    return best

"""Evaluate predictions against gold scores (canonical home: ``lib/metrics.py``)."""
from .metrics import evaluate, pearson, rmse, spearman

__all__ = ['pearson', 'spearman', 'rmse', 'evaluate']

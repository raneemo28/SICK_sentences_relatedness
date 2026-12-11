"""Shared neural-training helpers (early stopping).

``lib.models.recurrent.train_model`` and ``lib.models.attention.fit`` each
re-implemented the early-stopping bookkeeping (with slightly different
tolerances).  ``EarlyStopper`` owns that state machine; both loops call it
with their respective tolerances, so behaviour is unchanged.
"""
import copy


class EarlyStopper:
    """Track the best validation metric and decide when to stop.

    ``step(epoch, metric, state)`` records an epoch's validation metric
    (lower is better).  An epoch counts as an improvement only if it beats
    the incumbent best by more than ``tolerance``.  ``should_stop(epoch)``
    is true once ``patience`` consecutive epochs have passed without an
    improvement.  ``best_state`` holds a deep copy of the state (typically
    a model ``state_dict``) from the best epoch.
    """

    def __init__(self, patience, tolerance=0.0):
        self.patience = patience
        self.tolerance = tolerance
        self.best_metric = float('inf')
        self.best_epoch = 0
        self.bad = 0
        self.best_state = None

    def step(self, epoch, metric, state=None):
        """Record one epoch; returns True if it improved on the best so far."""
        if metric < self.best_metric - self.tolerance:
            self.best_metric = metric
            self.best_epoch = epoch
            self.best_state = copy.deepcopy(state) if state is not None else None
            self.bad = 0
            return True
        self.bad += 1
        return False

    def should_stop(self):
        return self.bad >= self.patience

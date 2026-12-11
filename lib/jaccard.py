"""Jaccard similarity over token sets (canonical home: ``lib/similarity.py``).

v1/v2 convention kept: two empty sets give 0.0.
"""
from .similarity import jaccard as _jaccard


def jaccard(a, b):
    return _jaccard(a, b, empty=0.0)

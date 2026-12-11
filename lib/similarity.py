"""Canonical similarity helpers (Jaccard, mean vectors, cosine).

One Jaccard implementation with an explicit empty-set policy:
``empty=0.0`` (the v1/v2 convention, also the default here) or ``empty=1.0``
(the v3 convention, where two empty sets are identical).  Callers pass the
policy their features were defined with, so existing results are unchanged.
"""
import numpy as np
from sklearn.preprocessing import normalize


def jaccard(a, b, *, empty=0.0):
    """Jaccard overlap of two iterables; ``empty`` is the value for two empty sets."""
    a, b = set(a), set(b)
    if not a and not b:
        return empty
    return len(a & b) / len(a | b)


def mean_vector(tokens, vectors):
    """Mean of the (GloVe/word2vec) vectors of the tokens (zeros if none found)."""
    found = [vectors[t] for t in tokens if t in vectors.key_to_index]
    return np.mean(found, axis=0) if found else np.zeros(vectors.vector_size)


def pair_cosine(A, B):
    """Row-wise cosine between matrices A and B; zero rows give cosine 0."""
    A, B = normalize(A), normalize(B)
    prod = A.multiply(B) if hasattr(A, 'multiply') else A * B
    return np.asarray(prod.sum(axis=1)).ravel()

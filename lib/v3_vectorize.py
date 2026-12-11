"""TF-IDF vectors and cosine similarity for SICK v3 (cosine: lib/similarity.py)."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .similarity import pair_cosine  # noqa: F401  (re-exported)
from .v3_preprocess import content


def fit_tfidf(sentences):
    """Fit a TfidfVectorizer (content tokenizer) on the given sentences."""
    vec = TfidfVectorizer(analyzer=content)
    vec.fit(sentences)
    return vec

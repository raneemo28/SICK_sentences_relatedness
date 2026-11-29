"""TF-IDF vectors and cosine similarity for SICK v3."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .v3_preprocess import content


def fit_tfidf(sentences):
    """Fit a TfidfVectorizer (content tokenizer) on the given sentences."""
    vec = TfidfVectorizer(analyzer=content)
    vec.fit(sentences)
    return vec


def pair_cosine(A, B):
    """Cosine between rows of A and B; zero rows give cosine 0."""
    A, B = normalize(A), normalize(B)
    prod = A.multiply(B) if hasattr(A, 'multiply') else A * B
    return np.asarray(prod.sum(axis=1)).ravel()

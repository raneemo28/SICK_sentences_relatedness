"""GloVe vector features for the v3 experiments (raw, IDF-weighted, aligned).

The v3b / v3c notebooks built these with closures over the loaded GloVe model
and the TF-IDF IDF table.  ``CentredGlove`` packages the same logic so the
merged notebook can import it instead of redefining the closures.
"""
import numpy as np

from .v3_preprocess import content


def mean_vector(tokens, vectors):
    """Mean of the GloVe vectors of the tokens (zero vector if none found)."""
    found = [vectors[t] for t in tokens if t in vectors.key_to_index]
    return np.mean(found, axis=0) if found else np.zeros(vectors.vector_size)


class CentredGlove:
    """GloVe vectors centred on the training mean and scaled to unit length.

    ``idf`` maps a content word to its TF-IDF weight and ``idf_max`` is the
    largest such weight (used for words the vectorizer never saw).  ``known`` is
    the iterable of training content words used to compute the centring mean.
    """

    def __init__(self, vectors, idf, idf_max, known):
        self.vectors = vectors
        self.idf = idf
        self.idf_max = float(idf_max)
        size = vectors.vector_size
        found = [w for w in known if w in vectors.key_to_index]
        self.mu = np.mean([vectors[w] for w in found], axis=0) if found else np.zeros(size)
        self._wv = {}

    def wv(self, w):
        """Centred, unit-length vector, or None for a word GloVe does not know."""
        if w not in self._wv:
            if w in self.vectors.key_to_index:
                v = self.vectors[w] - self.mu
                n = np.linalg.norm(v)
                self._wv[w] = v / n if n > 1e-9 else None
            else:
                self._wv[w] = None
        return self._wv[w]

    def idf_vector(self, text):
        """IDF-weighted average of the centred vectors of the content words."""
        pairs = [(self.idf.get(w, self.idf_max), self.wv(w)) for w in content(text)]
        pairs = [(wt, v) for wt, v in pairs if v is not None]
        if not pairs:
            return np.zeros(self.vectors.vector_size)
        return np.sum([wt * v for wt, v in pairs], axis=0) / sum(wt for wt, _ in pairs)

    def align_pair(self, a, b, weighted):
        """Mean best-match cosine between the content words, both directions."""
        ta = [w for w in dict.fromkeys(content(a)) if self.wv(w) is not None]
        tb = [w for w in dict.fromkeys(content(b)) if self.wv(w) is not None]
        if not ta or not tb:
            return 0.0
        S = np.vstack([self.wv(w) for w in ta]) @ np.vstack([self.wv(w) for w in tb]).T

        def directed(M, toks):
            best = M.max(axis=1)
            wts = np.array([self.idf.get(w, self.idf_max) for w in toks]) if weighted else np.ones(len(toks))
            return float((best * wts).sum() / wts.sum())

        return 0.5 * (directed(S, ta) + directed(S.T, tb))

    def align_min_pair(self, a, b):
        """The worst best-match cosine (both directions): one swapped word shows."""
        ta = [w for w in dict.fromkeys(content(a)) if self.wv(w) is not None]
        tb = [w for w in dict.fromkeys(content(b)) if self.wv(w) is not None]
        if not ta or not tb:
            return 0.0
        S = np.vstack([self.wv(w) for w in ta]) @ np.vstack([self.wv(w) for w in tb]).T
        return float(min(S.max(axis=1).min(), S.max(axis=0).min()))
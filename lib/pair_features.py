"""Compute all features for one sentence pair."""
from nltk.util import ngrams

from .char_trigrams import char_trigrams
from .constants import NEG, STOP, _lem, _stem
from .jaccard import jaccard
from .tokenize import tokenize


def pair_features(a, b):
    """All features for one sentence pair."""
    ta, tb = tokenize(a), tokenize(b)
    sa, sb = [_stem(w) for w in ta], [_stem(w) for w in tb]
    la, lb = [_lem(w) for w in ta], [_lem(w) for w in tb]
    return {
        "raw": jaccard(ta, tb),
        "lemma": jaccard(la, lb),
        "stem": jaccard(sa, sb),
        "stem_nostop": jaccard([w for w in sa if w not in STOP],
                               [w for w in sb if w not in STOP]),
        "bigram": jaccard(list(ngrams(sa, 2)), list(ngrams(sb, 2))),
        "char3": jaccard(char_trigrams(" ".join(ta)), char_trigrams(" ".join(tb))),
        "negdiff": float(bool(NEG & set(ta)) != bool(NEG & set(tb))),
        "lendiff": abs(len(ta) - len(tb)) / max(len(ta), len(tb), 1),
    }

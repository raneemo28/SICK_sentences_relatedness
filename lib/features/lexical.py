"""Lexical features: token/bigram/char similarities and the feature table.

Merges the v1 helpers (``pair_features``, ``build_feature_table``,
``combine_features``, ``char_trigrams``) with the v3 lexical helpers
(``numbers``, ``ngram_set``, ``char_ngram_set``, ``make_stem_set``).
The public ``jaccard`` here keeps the v3 convention (two empty sets are
identical, 1.0); the v1/v2 features use ``_jaccard0`` (empty -> 0.0) via
``lib.similarity`` so their values are unchanged.
"""
import re

import numpy as np
import pandas as pd
from nltk.util import ngrams

from ..constants import ADJ_COLS, NEG, SIM_COLS, STOP, _lem, _stem
from ..similarity import jaccard as _jaccard0
from ..text import content, tokenize, words


def char_trigrams(s):
    return [s[i:i + 3] for i in range(len(s) - 2)]


def combine_features(X, w, adj, sim_cols=SIM_COLS, adj_cols=ADJ_COLS):
    """Raw relatedness score: weighted similarity + adjustments."""
    return X[sim_cols].values @ np.asarray(w) + X[adj_cols].values @ np.asarray(adj)


def pair_features(a, b):
    """All features for one sentence pair."""
    ta, tb = tokenize(a), tokenize(b)
    sa, sb = [_stem(w) for w in ta], [_stem(w) for w in tb]
    la, lb = [_lem(w) for w in ta], [_lem(w) for w in tb]
    return {
        "raw": _jaccard0(ta, tb),
        "lemma": _jaccard0(la, lb),
        "stem": _jaccard0(sa, sb),
        "stem_nostop": _jaccard0([w for w in sa if w not in STOP],
                               [w for w in sb if w not in STOP]),
        "bigram": _jaccard0(list(ngrams(sa, 2)), list(ngrams(sb, 2))),
        "char3": _jaccard0(char_trigrams(" ".join(ta)), char_trigrams(" ".join(tb))),
        "negdiff": float(bool(NEG & set(ta)) != bool(NEG & set(tb))),
        "lendiff": abs(len(ta) - len(tb)) / max(len(ta), len(tb), 1),
    }


def build_feature_table(df, records=None):
    """Feature table for every sentence pair.

    With ``records=None`` (v1) builds the five v1 similarities plus
    negdiff/lendiff straight from the raw sentences.  With ``records``
    (the canonical Stanza record format from ``lib.features.stanza``)
    builds the seven v2 similarities (lemma, content, noun, verb, chunk,
    deps, verb_noun) plus the two adjustments.
    """
    if records is None:
        rows = [pair_features(a, b) for a, b in zip(df.sentence_A, df.sentence_B)]
        return pd.DataFrame(rows, index=df.index)

    from .stanza import sentence_feature_sets
    from .wordnet import verb_noun_similarity
    from ..constants import V2_SIM_COLS

    sets = {s: sentence_feature_sets(r) for s, r in records.items()}
    rows = []
    for a, b in zip(df.sentence_A, df.sentence_B):
        fa, fb = sets[a], sets[b]
        row = {c: _jaccard0(fa[c], fb[c]) for c in V2_SIM_COLS if c != "verb_noun"}
        row["verb_noun"] = verb_noun_similarity(records[a], records[b])
        row["negdiff"] = float(fa["neg"] != fb["neg"])
        longest = max(fa["n_content"], fb["n_content"], 1)
        row["lendiff"] = abs(fa["n_content"] - fb["n_content"]) / longest
        row["neg_any"] = float(fa["neg"] or fb["neg"])
        rows.append(row)
    return pd.DataFrame(rows, index=df.index)


NUMBER_WORDS = {'zero', 'one', 'two', 'three', 'four', 'five',
                'six', 'seven', 'eight', 'nine', 'ten'}


def numbers(text):
    """Number words and digits mentioned in a sentence."""
    return {w for w in re.findall(r'[a-z0-9]+', text.lower())
            if w in NUMBER_WORDS or w.isdigit()}


def jaccard(a, b):
    """Jaccard overlap; two empty sets are identical (1.0). Canonical impl: lib/similarity.py."""
    from ..similarity import jaccard as _jaccard
    return _jaccard(a, b, empty=1.0)


def ngram_set(seq, n):
    """Set of n-grams (as tuples) of a sequence."""
    return {tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)}


def char_ngram_set(text, n=3):
    """Set of character n-grams of the lowercased word sequence, space padded."""
    s = ' ' + ' '.join(words(text)) + ' '
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def make_stem_set(stemmer=None):
    """Return (stem, stem_set) sharing one cached Porter stemmer.

    ``stem_set(text)`` is the set of stems of the content words of ``text``.
    """
    if stemmer is None:
        from nltk.stem import PorterStemmer
        stemmer = PorterStemmer()
    cache = {}

    def stem(w):
        if w not in cache:
            cache[w] = stemmer.stem(w)
        return cache[w]

    def stem_set(text):
        return {stem(w) for w in content(text)}

    return stem, stem_set
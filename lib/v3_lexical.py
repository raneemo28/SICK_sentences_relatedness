"""Lexical helpers for the v3 SICK experiments (regex tokens, n-grams, stemming).

These mirror the inline helpers that the v3 / v3b / v3c notebooks each defined
separately.  ``jaccard`` here returns 1.0 when both sets are empty (two empty
sets are identical), which is the convention the v3 experiments use; the
``lib.jaccard`` used by v1/v2 returns 0.0 there and is deliberately left
untouched so the earlier notebooks keep their results.
"""
import re

from .v3_preprocess import STOP, NEG_WORDS, words, content, has_negation

NUMBER_WORDS = {'zero', 'one', 'two', 'three', 'four', 'five',
                'six', 'seven', 'eight', 'nine', 'ten'}


def numbers(text):
    """Number words and digits mentioned in a sentence."""
    return {w for w in re.findall(r'[a-z0-9]+', text.lower())
            if w in NUMBER_WORDS or w.isdigit()}


def jaccard(a, b):
    """Jaccard overlap; two empty sets are identical (1.0). Canonical impl: lib/similarity.py."""
    from .similarity import jaccard as _jaccard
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
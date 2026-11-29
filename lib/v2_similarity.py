"""WordNet verb/noun similarity for v2 features (Jaccard imported from lib)."""
from functools import lru_cache

import nltk

from .jaccard import jaccard

_WN = None  # cached wordnet module, loaded lazily


def _get_wn():
    global _WN
    if _WN is not None:
        return _WN
    try:
        nltk.data.find("corpora/wordnet")          # finds the folder or the .zip
    except LookupError:
        try:
            nltk.data.find("corpora/wordnet.zip")
        except LookupError:
            print("WordNet missing")
            _WN = False
            return _WN
    from nltk.corpus import wordnet as wn
    try:
        wn.ensure_loaded()                          # unzips and loads now
    except LookupError:
        print("WordNet missing")
        _WN = False
        return _WN
    _WN = wn
    return _WN


@lru_cache(maxsize=None)
def _wn_sim(w1, w2):
    """Best Wu-Palmer synonymy (0..1) between synsets of two words."""
    wn = _get_wn()
    if not wn or not w1 or not w2:
        return 0.0
    best = 0.0
    for s1 in wn.synsets(w1):
        for s2 in wn.synsets(w2):
            s = s1.wup_similarity(s2)
            if s is not None and s > best:
                best = s
    return best


def main_verb(rec):
    """Lemma of the root verb, else the first VERB token."""
    for lem, upos, head, _ in rec:
        if head == 0 and upos == "VERB":
            return lem
    for lem, upos, _, _ in rec:
        if upos == "VERB":
            return lem
    return None


def nouns(rec):
    """Lemmas tagged NOUN or PROPN."""
    return {lem for lem, upos, _, _ in rec if upos in ("NOUN", "PROPN")}


def _best_sim(query, targets):
    if not query or not targets:
        return 0.0
    return max(_wn_sim(query, t) for t in targets)


def _pool(rec):
    """The main verb plus the nouns of a sentence."""
    verb = main_verb(rec)
    return nouns(rec) | ({verb} if verb else set())


def verb_noun_similarity(rec_a, rec_b):
    """Average WordNet synonymy of the words that differ between two sentences.

    Each sentence contributes its main verb and its nouns. Words that appear in
    both sentences are left out, because they match perfectly and would push the
    score to 1. Every remaining (different) word is scored by its best
    Wu-Palmer similarity to the verb/noun words of the other sentence, and the
    feature is the mean of these scores over the different words of both
    sentences, in [0, 1].

    Both sentences with identical verb/noun words give 1.0; no verb or noun at
    all gives 0.0. Degrades to 0.0 for the different words when WordNet data is
    unavailable (e.g. offline).
    """
    pa, pb = _pool(rec_a), _pool(rec_b)
    if not pa and not pb:
        return 0.0
    scores = ([_best_sim(w, pb) for w in pa - pb]
              + [_best_sim(w, pa) for w in pb - pa])
    return sum(scores) / len(scores) if scores else 1.0

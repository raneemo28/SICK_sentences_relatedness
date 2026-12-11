"""WordNet synonymy: Lesk senses, Wu-Palmer, soft overlap, antonyms, explanation.

One module for both WordNet engines: the v2 pooled verb/noun similarity
(``verb_noun_similarity``) and the v3b scorers (``VerbNounScorer``,
``SoftOverlap``, ``AntonymScorer``, Lesk-based ``wup_feature``), all on the
canonical Stanza record format from ``lib.features.stanza``.
"""
from functools import lru_cache

import nltk
import numpy as np
import pandas as pd
from IPython.display import display
from nltk.wsd import lesk

from ..text import content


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
        if head in (0, 'ROOT') and upos == "VERB":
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


SENSES = {}
WUP_CACHE = {}


def senses(sentence):
    """Word -> Lesk synset for every content word, cached per sentence."""
    if sentence not in SENSES:
        context = content(sentence)
        SENSES[sentence] = {w: lesk(context, w) for w in dict.fromkeys(context)}
    return SENSES[sentence]


def sense_set(sentence, pos=None):
    """Set of chosen synset names, optionally filtered by part of speech."""
    out = set()
    for w, s in senses(sentence).items():
        if pos is None:
            out.add(s.name() if s is not None else 'tok:' + w)
        elif s is not None and s.pos() == pos:
            out.add(s.name())
    return out


def ontology_similarity(s1, s2):
    """Wu-Palmer similarity between two synsets (None if incomparable)."""
    if s1 is None or s2 is None:
        return None
    if s1 == s2:
        return 1.0
    if s1.pos() != s2.pos():
        return None
    key = (s1.name(), s2.name())
    if key not in WUP_CACHE:
        WUP_CACHE[key] = s1.wup_similarity(s2)
    return WUP_CACHE[key]


def differing_nouns_verbs(a, b):
    """Nouns and verbs whose Lesk sense differs between the two sentences."""
    sa, sb = senses(a), senses(b)
    da = {w for w in set(sa) - set(sb) if sa[w] is not None and sa[w].pos() in ('n', 'v')}
    db = {w for w in set(sb) - set(sa) if sb[w] is not None and sb[w].pos() in ('n', 'v')}
    return da, db


def wup_feature(a, b):
    """Mean best Wu-Palmer score over differing nouns/verbs (1.0 if none differ)."""
    da, db = differing_nouns_verbs(a, b)
    if not da and not db:
        return 1.0
    sa, sb = senses(a), senses(b)
    scores = []
    for mine, other, s_mine, s_other in ((da, db, sa, sb), (db, da, sb, sa)):
        for w in mine:
            cand = [ontology_similarity(s_mine[w], s_other[v]) for v in other]
            cand = [c for c in cand if c is not None]
            scores.append(max(cand) if cand else 0.0)
    return float(np.mean(scores))


class SoftOverlap:
    """WordNet soft overlap without disambiguation (the v3b ``wn_overlap``).

    A content word is covered when the other sentence has the same word or a
    word that shares a synset among its first ``senses_per_word`` senses.  The
    score is the share of covered words, averaged over both directions.
    """

    def __init__(self, wn, senses_per_word=3):
        self.wn = wn
        self.senses_per_word = senses_per_word
        self.cache = {}

    def _syn(self, word):
        if word not in self.cache:
            self.cache[word] = frozenset(
                s.name() for s in self.wn.synsets(word)[:self.senses_per_word])
        return self.cache[word]

    def _covered(self, ws, others):
        other_set = set(others)
        other_syn = set().union(*[self._syn(o) for o in others]) if others else set()
        hits = sum(1 for w in ws if w in other_set or (self._syn(w) & other_syn))
        return hits / len(ws)

    def pair(self, a, b):
        ta, tb = list(dict.fromkeys(content(a))), list(dict.fromkeys(content(b)))
        if not ta and not tb:
            return 1.0
        if not ta or not tb:
            return 0.0
        return 0.5 * (self._covered(ta, tb) + self._covered(tb, ta))


class AntonymScorer:
    """1.0 when a content word of one sentence has a WordNet antonym in the other."""

    def __init__(self, wn, senses_per_word=3):
        self.wn = wn
        self.senses_per_word = senses_per_word
        self.cache = {}

    @staticmethod
    def _base(word):
        from nltk.corpus import wordnet as wn
        return wn.morphy(word) or word

    def _antonyms(self, word):
        if word not in self.cache:
            out = set()
            for s in self.wn.synsets(word)[:self.senses_per_word]:
                for lem in s.lemmas():
                    for ant in lem.antonyms():
                        out.add(ant.name().lower())
            self.cache[word] = frozenset(out)
        return self.cache[word]

    def pair(self, a, b):
        ca, cb = set(content(a)), set(content(b))
        da, db = ca - cb, cb - ca
        da_base, db_base = {self._base(w) for w in da}, {self._base(w) for w in db}
        return float(any(self._antonyms(w) & db_base for w in da)
                     or any(self._antonyms(w) & da_base for w in db))


class VerbNounScorer:
    """WordNet Wu-Palmer synonymy of the nouns/verbs that differ (v3b feature).

    Each differing word is scored by its best match, over its first
    ``senses_per_word`` senses, among the other sentence's nouns/verbs of the
    same part of speech; the feature is the mean over both directions, 1.0 when
    nothing differs.
    """

    def __init__(self, wn, senses_per_word=3):
        self.wn = wn
        self.senses_per_word = senses_per_word
        self.cache = {}

    def _wup(self, w1, p1, w2, p2):
        if p1 != p2:
            return None
        key = (w1, w2, p1)
        if key not in self.cache:
            best = None
            for s1 in self.wn.synsets(w1, p1)[:self.senses_per_word]:
                for s2 in self.wn.synsets(w2, p2)[:self.senses_per_word]:
                    v = s1.wup_similarity(s2)
                    if v is not None and (best is None or v > best):
                        best = v
            self.cache[key] = best
        return self.cache[key]

    @staticmethod
    def _nv(rec):
        return {(l, 'n' if u in ('NOUN', 'PROPN') else 'v')
                for l, u, h, r in rec if u in ('NOUN', 'PROPN', 'VERB')}

    def pair(self, ra, rb):
        A, B = self._nv(ra), self._nv(rb)
        la, lb = {l for l, _ in A}, {l for l, _ in B}
        dA, dB = [x for x in A if x[0] not in lb], [x for x in B if x[0] not in la]
        if not dA and not dB:
            return 1.0
        scores = []
        for mine, other in ((dA, B), (dB, A)):
            for l, p in mine:
                cand = [self._wup(l, p, l2, p2) for l2, p2 in other]
                cand = [c for c in cand if c is not None]
                scores.append(max(cand) if cand else 0.0)
        import numpy as np
        return float(np.mean(scores))

def explain_pair(i, sA, sB, y, negdiff, vec, X, WORDNET_OK):
    """Print a step-by-step trace of pair i: tokens, TF-IDF weights, senses, Wu-Palmer, feature row."""
    a, b = sA[i], sB[i]
    print('A:', a)
    print('B:', b)
    print('Gold relatedness: %.1f | negation differs: %s' % (y[i], bool(negdiff[i])))
    print('\nContent tokens A:', content(a))
    print('Content tokens B:', content(b))
    names = vec.get_feature_names_out()
    for tag, s in (('A', a), ('B', b)):
        row = vec.transform([s]).toarray()[0]
        nz = row.nonzero()[0]
        print(f'\nTF-IDF weights of {tag} (unit length):')
        display(pd.Series(row[nz], index=names[nz]).sort_values(ascending=False).round(3).to_frame('weight').T)
    if WORDNET_OK:
        rows = []
        for tag, s in (('A', a), ('B', b)):
            for w, syn in senses(s).items():
                rows.append({'sentence': tag, 'word': w, 'lesk sense': syn.name() if syn else None,
                             'pos': syn.pos() if syn else None, 'definition': syn.definition() if syn else None})
        print('\nSenses chosen by Lesk:')
        display(pd.DataFrame(rows))
        da, db = differing_nouns_verbs(a, b)
        print('Differing nouns and verbs in A:', sorted(da), '| in B:', sorted(db))
        pairs = [{'word_A': u, 'word_B': v, 'wup': ontology_similarity(senses(a)[u], senses(b)[v])}
                 for u in sorted(da) for v in sorted(db)]
        if pairs:
            display(pd.DataFrame(pairs).round(3))
    print('\nFeature row:')
    display(X.iloc[[i]].round(3))

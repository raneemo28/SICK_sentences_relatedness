"""WordNet / Lesk senses and Wu-Palmer synonymy for SICK v3."""
import numpy as np
from nltk.wsd import lesk

from .v3_preprocess import content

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

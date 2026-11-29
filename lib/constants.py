"""Shared constants for SICK v1 (classical NLP) and v2 (Stanza + NLTK + WordNet).

The NLTK corpora are loaded lazily and never trigger a blocking download at
import time, so the package stays importable offline (wordnet/stopwords simply
degrade to a fallback when unavailable).
"""
from pathlib import Path

import nltk
from nltk.stem import PorterStemmer, WordNetLemmatizer

_stem = PorterStemmer().stem
_lem = WordNetLemmatizer().lemmatize


def _has_corpus(name):
    for base in nltk.data.path:
        if (Path(base) / name).exists():
            return True
    return False


def _stopwords():
    if _has_corpus("corpora/stopwords"):
        from nltk.corpus import stopwords
        return set(stopwords.words("english")) - {"no", "not", "nor"}
    # Offline fallback so v1 still runs without the stopwords corpus.
    return {
        "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
        "at", "by", "for", "with", "about", "against", "between", "into",
        "through", "during", "before", "after", "above", "below", "to",
        "from", "up", "down", "in", "out", "on", "off", "over", "under",
        "again", "further", "once", "here", "there", "where", "why", "how",
        "all", "each", "few", "more", "most", "other", "some", "such",
        "own", "same", "so", "than", "too", "very", "can", "will", "just",
        "should", "now",
    }


# ---- v1: regex tokenization + stemming + lemmatization + n-grams ----
STOP = _stopwords()
NEG = {"no", "not", "nobody", "nothing", "never", "without", "none", "n't"}
V1_SIM_COLS = ["stem", "lemma", "stem_nostop", "bigram", "char3"]
V1_ADJ_COLS = ["negdiff", "lendiff"]

# ---- v2: Stanza + NLTK + WordNet ----
V2_SIM_COLS = ["lemma", "content", "noun", "verb", "chunk", "deps", "verb_noun"]
V2_ADJ_COLS = ["negdiff", "lendiff"]
PACKAGES_EN = {
    "tokenize": "combined_nocharlm", "mwt": "combined",
    "pos": "combined_nocharlm", "lemma": "combined_nocharlm",
    "depparse": "combined_nocharlm",
}
CONTENT_UPOS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"}
NEGATION = {"not", "n't", "no", "nobody", "nothing", "never", "none",
            "without", "nowhere"}
DEP_KEEP = {"nsubj", "obj", "iobj", "obl", "nmod", "amod", "advmod", "compound",
            "xcomp", "ccomp", "acl", "nummod", "conj", "appos", "flat"}
CHUNK_PATTERN = r"NP: {<DET>?(<ADV>?<ADJ>)*<NOUN|PROPN>+}"

# Active pipeline defaults (v2).
SIM_COLS = V2_SIM_COLS
ADJ_COLS = V2_ADJ_COLS

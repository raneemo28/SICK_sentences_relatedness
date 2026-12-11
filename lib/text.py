"""Canonical text handling for the whole project (tokenizers + word sets).

One home for the regex tokenizers that used to live in ``lib/tokenize.py``,
``lib/v3_preprocess.py``, ``lib/v4e_stack.py`` and ad-hoc notebook cells.  The
the variants differ (digits kept or dropped, ``n't`` expanded or kept),
so the options are explicit parameters with defaults that reproduce the
v3/v4 behaviour used by the current experiments:

- ``tokenize``  — v1 regex: lowercase, keeps digits and contractions whole.
- ``words``     — v3/v4 regex: letters only, ``n't`` expanded to `` not`` so
  negation stays a visible word.
- ``content``   — ``words`` minus the v3 stop list and negation words.

The word *sets* also differ (NLTK stopwords for v1/v2 in
``lib.constants`` vs the hand-picked v3 list).  Both are exposed here under
explicit names (``STOP_V1``, ``STOP_V3``); existing call sites keep importing
their previous set (via ``lib.constants`` /
``lib.v3_preprocess``) so results are unchanged.  ``NEGATION_ALL`` is the union
for new code that wants the widest negation coverage.
"""
import re

from .constants import NEG as NEG_V1
from .constants import STOP as STOP_V1

# ---- v3/v4 sets (the sets used by the v3 experiments) ----
STOP_V3 = {'a', 'an', 'the', 'of', 'on', 'by', 'in', 'to', 'and', 'is', 'was', 'we', 'at',
           'are', 'were', 'be', 'been', 'being', 'it', 'its', 'with', 'for', 'from', 'as',
           'that', 'this', 'there', 'some', 'his', 'her', 'their', 'has', 'have', 'while',
           'do', 'does', 'did', 'who', 'which', 's', 'ca', 'wo'}
NEG_WORDS_V3 = {'no', 'not', 'nobody', 'nothing', 'never', 'without', 'none'}

# ---- canonical negation union (new code) ----
NEGATION_ALL = NEG_V1 | NEG_WORDS_V3 | {'nowhere', 'neither', 'nor'}

STOP = STOP_V1          # default name (v1/v2 semantics)
NEG_WORDS = NEG_WORDS_V3

_TOKENIZE_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(s):
    """v1 tokenizer: lowercase words, keeping digits and contractions whole."""
    return _TOKENIZE_RE.findall(s.lower())


def words(text):
    """v3/v4 tokenizer: lowercase letters only; ``n't`` expanded to `` not``."""
    text = re.sub(r"n't\b", ' not', text.lower())
    return re.findall(r'[a-z]+', text)


def content(text, stop=STOP_V3, neg=NEG_WORDS_V3):
    """Content words: ``words`` with stop words and negation words removed."""
    return [w for w in words(text) if w not in stop and w not in neg]


def has_negation(text, neg=NEG_WORDS_V3):
    """True if the sentence contains a negation word (v3 set by default)."""
    return any(w in neg for w in words(text))

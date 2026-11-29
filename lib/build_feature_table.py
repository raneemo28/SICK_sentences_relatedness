"""Build a feature table for all SICK pairs.

v1 path (records=None):  regex/stem/lemma/n-gram similarities via pair_features.
v2 path (records given):  seven Stanza/NLTK/WordNet similarities plus adjustments.
"""
import pandas as pd

from .pair_features import pair_features
from .v2_feature_sets import sentence_feature_sets
from .v2_similarity import jaccard, verb_noun_similarity
from .constants import V1_SIM_COLS, V1_ADJ_COLS, V2_SIM_COLS, V2_ADJ_COLS


def build_feature_table(df, records=None):
    """Feature table for every sentence pair.

    With ``records=None`` (v1) builds the five v1 similarities plus negdiff/lendiff
    straight from the raw sentences.  With ``records`` (v2) builds the seven v2
    similarities (lemma, content, noun, verb, chunk, deps, verb_noun) plus the two
    adjustments from the cached Stanza records.
    """
    if records is None:
        rows = [pair_features(a, b) for a, b in zip(df.sentence_A, df.sentence_B)]
        return pd.DataFrame(rows, index=df.index)

    sets = {s: sentence_feature_sets(r) for s, r in records.items()}
    rows = []
    for a, b in zip(df.sentence_A, df.sentence_B):
        fa, fb = sets[a], sets[b]
        row = {c: jaccard(fa[c], fb[c]) for c in V2_SIM_COLS if c != "verb_noun"}
        row["verb_noun"] = verb_noun_similarity(records[a], records[b])
        row["negdiff"] = float(fa["neg"] != fb["neg"])
        longest = max(fa["n_content"], fb["n_content"], 1)
        row["lendiff"] = abs(fa["n_content"] - fb["n_content"]) / longest
        row["neg_any"] = float(fa["neg"] or fb["neg"])
        rows.append(row)
    return pd.DataFrame(rows, index=df.index)

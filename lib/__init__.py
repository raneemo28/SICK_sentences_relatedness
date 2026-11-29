"""Public API for the SICK relatedness lib (v1 classical NLP + v2 Stanza/NLTK).

v1 helpers (regex/tokenize/stem/lemma/n-gram):
    load_sick, split_train_test, tokenize, jaccard, char_trigrams,
    pair_features, build_feature_table, combine_features,
    grid_search_weights, grid_search_calibration, evaluate, worst_errors
v2 helpers (Stanza + NLTK + WordNet):
    load_pipeline, annotate_sentences,
    sentence_feature_sets, noun_chunks, dep_triples,
    verb_noun_similarity, main_verb, nouns, jaccard,
    build_feature_table, grid_search_weights, grid_search_calibration,
    evaluate, worst_errors
"""
from scipy.stats import pearsonr, spearmanr

from .constants import (V1_SIM_COLS, V1_ADJ_COLS, V2_SIM_COLS, V2_ADJ_COLS,
                        SIM_COLS, ADJ_COLS, NEG, STOP, PACKAGES_EN,
                        CONTENT_UPOS, NEGATION, DEP_KEEP, CHUNK_PATTERN)
from .load_sick import load_sick
from .split_train_test import split_train_test
from .tokenize import tokenize
from .jaccard import jaccard
from .char_trigrams import char_trigrams
from .pair_features import pair_features
from .build_feature_table import build_feature_table
from .combine_features import combine_features
from .grid_search_weights import grid_search_weights
from .grid_search_calibration import grid_search_calibration
from .evaluate import pearson, spearman, rmse, evaluate
from .worst_errors import worst_errors
from .stanza_pipeline import load_pipeline, annotate_sentences
from .v2_feature_sets import sentence_feature_sets, noun_chunks, dep_triples
from .v2_similarity import verb_noun_similarity, main_verb, nouns
from .v3_preprocess import STOP as V3_STOP, NEG_WORDS, words, content, has_negation
from .v3_vectorize import fit_tfidf, pair_cosine
from .v3_wordnet import SENSES, WUP_CACHE, senses, sense_set, ontology_similarity, differing_nouns_verbs, wup_feature
from .v3_embed import mean_vector
from .v3_grid import weight_grid
from .v3_explain import explain_pair

__all__ = [
    "V1_SIM_COLS", "V1_ADJ_COLS", "V2_SIM_COLS", "V2_ADJ_COLS",
    "SIM_COLS", "ADJ_COLS", "NEG", "STOP", "PACKAGES_EN",
    "CONTENT_UPOS", "NEGATION", "DEP_KEEP", "CHUNK_PATTERN",
    "load_sick", "split_train_test", "tokenize", "jaccard", "char_trigrams",
    "pair_features", "build_feature_table", "combine_features",
    "grid_search_weights", "grid_search_calibration",
    "pearson", "spearman", "rmse", "evaluate", "worst_errors",
    "pearsonr", "spearmanr",
    "load_pipeline", "annotate_sentences",
    "sentence_feature_sets", "noun_chunks", "dep_triples",
    "verb_noun_similarity", "main_verb", "nouns",
    # v3: semantics-lecture toolkit (TF-IDF / LSA / WordNet / GloVe)
    "V3_STOP", "NEG_WORDS", "words", "content", "has_negation",
    "fit_tfidf", "pair_cosine",
    "SENSES", "WUP_CACHE", "senses", "sense_set", "ontology_similarity",
    "differing_nouns_verbs", "wup_feature",
    "mean_vector", "weight_grid", "explain_pair",
]

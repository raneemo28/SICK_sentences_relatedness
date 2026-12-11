"""Public API for the SICK relatedness lib (v1 classical NLP + v2/v3 + v4 core).

Lazy (PEP 562): importing ``lib`` is cheap and offline-safe — submodules load
on first attribute access.  The v1–v3 names remain available for
the older notebooks; new code should import from the canonical modules
(``lib.text``, ``lib.similarity``, ``lib.metrics``, ``lib.splits``,
``lib.search``) and from the version modules (``lib.v4_nn``,
``lib.v4d_attention``, ``lib.v4e_stack``, ...) directly.
"""
import importlib

_LAZY = {
    # constants
    'V1_SIM_COLS': ('constants', 'V1_SIM_COLS'), 'V1_ADJ_COLS': ('constants', 'V1_ADJ_COLS'),
    'V2_SIM_COLS': ('constants', 'V2_SIM_COLS'), 'V2_ADJ_COLS': ('constants', 'V2_ADJ_COLS'),
    'SIM_COLS': ('constants', 'SIM_COLS'), 'ADJ_COLS': ('constants', 'ADJ_COLS'),
    'NEG': ('constants', 'NEG'), 'STOP': ('constants', 'STOP'),
    'PACKAGES_EN': ('constants', 'PACKAGES_EN'), 'CONTENT_UPOS': ('constants', 'CONTENT_UPOS'),
    'NEGATION': ('constants', 'NEGATION'), 'DEP_KEEP': ('constants', 'DEP_KEEP'),
    'CHUNK_PATTERN': ('constants', 'CHUNK_PATTERN'),
    # v1 core
    'load_sick': ('load_sick', 'load_sick'), 'split_train_test': ('split_train_test', 'split_train_test'),
    'tokenize': ('text', 'tokenize'), 'jaccard': ('jaccard', 'jaccard'),
    'char_trigrams': ('char_trigrams', 'char_trigrams'),
    'pair_features': ('pair_features', 'pair_features'),
    'build_feature_table': ('build_feature_table', 'build_feature_table'),
    'combine_features': ('combine_features', 'combine_features'),
    'grid_search_weights': ('grid_search_weights', 'grid_search_weights'),
    'grid_search_calibration': ('grid_search_calibration', 'grid_search_calibration'),
    'pearson': ('metrics', 'pearson'), 'spearman': ('metrics', 'spearman'),
    'rmse': ('metrics', 'rmse'), 'evaluate': ('metrics', 'evaluate'),
    'worst_errors': ('worst_errors', 'worst_errors'),
    'pearsonr': ('scipy.stats', 'pearsonr'), 'spearmanr': ('scipy.stats', 'spearmanr'),
    # v2
    'load_pipeline': ('stanza_pipeline', 'load_pipeline'),
    'annotate_sentences': ('stanza_pipeline', 'annotate_sentences'),
    'sentence_feature_sets': ('v2_feature_sets', 'sentence_feature_sets'),
    'noun_chunks': ('v2_feature_sets', 'noun_chunks'), 'dep_triples': ('v2_feature_sets', 'dep_triples'),
    'verb_noun_similarity': ('v2_similarity', 'verb_noun_similarity'),
    'main_verb': ('v2_similarity', 'main_verb'), 'nouns': ('v2_similarity', 'nouns'),
    # v3
    'V3_STOP': ('v3_preprocess', 'STOP'), 'NEG_WORDS': ('v3_preprocess', 'NEG_WORDS'),
    'words': ('text', 'words'), 'content': ('text', 'content'),
    'has_negation': ('text', 'has_negation'),
    'fit_tfidf': ('v3_vectorize', 'fit_tfidf'), 'pair_cosine': ('similarity', 'pair_cosine'),
    'SENSES': ('v3_wordnet', 'SENSES'), 'WUP_CACHE': ('v3_wordnet', 'WUP_CACHE'),
    'senses': ('v3_wordnet', 'senses'), 'sense_set': ('v3_wordnet', 'sense_set'),
    'ontology_similarity': ('v3_wordnet', 'ontology_similarity'),
    'differing_nouns_verbs': ('v3_wordnet', 'differing_nouns_verbs'),
    'wup_feature': ('v3_wordnet', 'wup_feature'),
    'mean_vector': ('similarity', 'mean_vector'), 'weight_grid': ('search', 'weight_grid'),
    'explain_pair': ('v3_explain', 'explain_pair'),
    # canonical additions
    'sick_splits': ('splits', 'sick_splits'), 'train_test_masks': ('splits', 'train_test_masks'),
    'search_weights': ('search', 'search_weights'),
    'calibrate_linear': ('search', 'calibrate_linear'),
    'NEGATION_ALL': ('text', 'NEGATION_ALL'),
}

__all__ = sorted(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        mod_name, attr = _LAZY[name]
        if mod_name.startswith('scipy'):
            value = getattr(importlib.import_module(mod_name), attr)
        else:
            value = getattr(importlib.import_module('.' + mod_name, __package__), attr)
        globals()[name] = value
        return value
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


def __dir__():
    return sorted(__all__)


# Names that collide with submodule filenames (lib/tokenize.py, lib/jaccard.py,
# ...) must be bound eagerly: `from lib import tokenize` would otherwise find
# the submodule instead of the function.  Two passes: the first triggers all
# submodule loads (importing e.g. build_feature_table loads lib.tokenize as a
# submodule, which would overwrite the function binding), the second binds.
_EAGER = ('tokenize', 'jaccard', 'load_sick', 'split_train_test', 'char_trigrams',
          'pair_features', 'build_feature_table', 'combine_features',
          'grid_search_weights', 'grid_search_calibration', 'evaluate', 'worst_errors')
for _name in _EAGER:
    try:
        __getattr__(_name)
    except Exception:
        pass
for _name in _EAGER:
    try:
        globals()[_name] = __getattr__(_name)
    except Exception:
        pass
del _name, _EAGER

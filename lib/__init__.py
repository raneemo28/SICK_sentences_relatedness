"""Public API for the SICK relatedness lib.

Lazy (PEP 562): importing ``lib`` is cheap and offline-safe — submodules load
on first attribute access.  The v1–v3 names remain available for the older
notebooks; new code should import from the canonical modules (``lib.text``,
``lib.similarity``, ``lib.metrics``, ``lib.splits``, ``lib.search``,
``lib.config``, ``lib.experiment``) and the feature/model subpackages
(``lib.features.*``, ``lib.models.*``) directly.
"""
import importlib

_LAZY = {
    # constants
    'V1_SIM_COLS': ('constants', 'V1_SIM_COLS'), 'V1_ADJ_COLS': ('constants', 'V1_ADJ_COLS'),
    'V2_SIM_COLS': ('constants', 'V2_SIM_COLS'), 'V2_ADJ_COLS': ('constants', 'V2_ADJ_COLS'),
    'SIM_COLS': ('constants', 'SIM_COLS'), 'ADJ_COLS': ('constants', 'ADJ_COLS'),
    'NEG': ('constants', 'NEG'), 'STOP': ('constants', 'STOP'),
    'PACKAGES_EN': ('features.stanza', 'PACKAGES_EN'), 'CONTENT_UPOS': ('constants', 'CONTENT_UPOS'),
    'NEGATION': ('constants', 'NEGATION'), 'DEP_KEEP': ('constants', 'DEP_KEEP'),
    'CHUNK_PATTERN': ('constants', 'CHUNK_PATTERN'),
    # core
    'load_sick': ('data', 'load_sick'), 'split_train_test': ('splits', 'train_test_masks'),
    'tokenize': ('text', 'tokenize'), 'jaccard': ('similarity', 'jaccard'),
    'char_trigrams': ('features.lexical', 'char_trigrams'),
    'pair_features': ('features.lexical', 'pair_features'),
    'build_feature_table': ('features.lexical', 'build_feature_table'),
    'combine_features': ('features.lexical', 'combine_features'),
    'grid_search_weights': ('search', 'grid_search_weights'),
    'grid_search_calibration': ('search', 'grid_search_calibration'),
    'pearson': ('metrics', 'pearson'), 'spearman': ('metrics', 'spearman'),
    'rmse': ('metrics', 'rmse'), 'evaluate': ('metrics', 'evaluate'),
    'worst_errors': ('metrics', 'worst_errors'),
    'pearsonr': ('scipy.stats', 'pearsonr'), 'spearmanr': ('scipy.stats', 'spearmanr'),
    # Stanza / WordNet features
    'load_pipeline': ('features.stanza', 'load_pipeline'),
    'annotate_sentences': ('features.stanza', 'annotate_sentences'),
    'sentence_feature_sets': ('features.stanza', 'sentence_feature_sets'),
    'noun_chunks': ('features.stanza', 'noun_chunks'), 'dep_triples': ('features.stanza', 'dep_triples'),
    'verb_noun_similarity': ('features.wordnet', 'verb_noun_similarity'),
    'main_verb': ('features.wordnet', 'main_verb'), 'nouns': ('features.wordnet', 'nouns'),
    # v3
    'V3_STOP': ('text', 'STOP_V3'), 'NEG_WORDS': ('text', 'NEG_WORDS_V3'),
    'words': ('text', 'words'), 'content': ('text', 'content'),
    'has_negation': ('text', 'has_negation'),
    'fit_tfidf': ('features.vectorize', 'fit_tfidf'), 'pair_cosine': ('similarity', 'pair_cosine'),
    'SENSES': ('features.wordnet', 'SENSES'), 'WUP_CACHE': ('features.wordnet', 'WUP_CACHE'),
    'senses': ('features.wordnet', 'senses'), 'sense_set': ('features.wordnet', 'sense_set'),
    'ontology_similarity': ('features.wordnet', 'ontology_similarity'),
    'differing_nouns_verbs': ('features.wordnet', 'differing_nouns_verbs'),
    'wup_feature': ('features.wordnet', 'wup_feature'),
    'mean_vector': ('similarity', 'mean_vector'), 'weight_grid': ('search', 'weight_grid'),
    'explain_pair': ('features.wordnet', 'explain_pair'),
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
        if mod_name == 'scipy.stats':
            module = importlib.import_module(mod_name)
        else:
            module = importlib.import_module('.' + mod_name, __package__)
        value = getattr(module, attr)
        globals()[name] = value
        return value
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


def __dir__():
    return sorted(__all__)

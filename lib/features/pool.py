"""The v3b feature pool as one function (used by the v4 notebooks).

v3b built its 17-feature pool inside the notebook.  ``build_feature_pool``
packages the same steps so v4a (linear models) and v4e (stacking) share one
table:

    v1 lexical   stem_nostop, bigram, char3
    v2 Stanza    lemma, content, noun, verb, chunk, deps, verb_noun
    v3 semantic  tfidf, lsa, wn_overlap, glove
    new in v3b   glove_idf, glove_align, glove_align_u
    adjustments  negdiff, lendiff, numdiff

Every resource is optional.  When NLTK, WordNet, Stanza or GloVe is missing,
the features that need it are left out and ``info['skipped']`` says why, so the
pool is smaller but everything else still runs.  The finished table is cached
as a CSV (``cache_csv``) because the slow parts (Stanza, WordNet) do not change
between notebooks.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

from ..metrics import pearson
from ..similarity import mean_vector
from .vectorize import CentredGlove
from .lexical import char_ngram_set, jaccard, make_stem_set, ngram_set, numbers
from ..text import content, has_negation, words
from .vectorize import fit_tfidf, pair_cosine

FAMILY = {'stem_nostop': 'v1', 'bigram': 'v1', 'char3': 'v1',
          'lemma': 'v2', 'content': 'v2', 'noun': 'v2', 'verb': 'v2',
          'chunk': 'v2', 'deps': 'v2', 'verb_noun': 'v2',
          'tfidf': 'v3', 'lsa': 'v3', 'wn_overlap': 'v3', 'glove': 'v3',
          'glove_idf': 'new', 'glove_align': 'new', 'glove_align_u': 'new'}
ADJ_COLS = ['negdiff', 'lendiff', 'numdiff']
LSA_K_CANDIDATES = [25, 50, 100, 150, 200]
CACHE_VERSION = '1'


def _pair_ids_hash(pair_ids):
    h = hashlib.sha256()
    h.update(np.asarray(pair_ids, dtype=np.int64).tobytes())
    return h.hexdigest()


def _manifest_path(cache_csv):
    return cache_csv.with_suffix('.manifest.json')


def _optional_wordnet(nltk_dir):
    """Return (nltk_ok, wordnet module or None)."""
    try:
        import nltk
        if nltk_dir is not None and Path(nltk_dir).exists():
            nltk.data.path.insert(0, str(nltk_dir))
        from nltk.corpus import wordnet as wn
        wn.synsets('dog')
        return True, wn
    except Exception:
        return False, None


def _optional_glove(resource_dir, names):
    try:
        from gensim.models import KeyedVectors
    except Exception:
        return None, None
    for name in names:
        path = Path(resource_dir) / name
        if path.exists():
            return KeyedVectors.load(str(path)), name
    return None, None


def _stanza_records(sentences, cache_path, model_dir):
    """Stanza records for every sentence: from the pickle cache when it is complete
    (no Stanza install needed), otherwise by annotating the missing ones."""
    import pickle
    cache_path = Path(cache_path)
    if cache_path.exists():
        with open(cache_path, 'rb') as f:
            cache = pickle.load(f)
        if all(s in cache for s in sentences):
            return {s: cache[s] for s in dict.fromkeys(sentences)}
    from .stanza import annotate_sentences
    return annotate_sentences(sentences, cache_path, model_dir)


def build_feature_pool(df, resource_dir, stanza_cache=None, stanza_model_dir=None,
                       glove_names=('glove-wiki-gigaword-300.kv', 'glove-wiki-gigaword-200.kv',
                                    'glove-wiki-gigaword-100.kv', 'glove-wiki-gigaword-50.kv'),
                       senses_per_word=3, random_state=0, cache_csv=None, verbose=True,
                       strict=False):
    """Build the v3b pool for every pair of ``df``.

    Returns ``(X, info)``.  ``X`` has one row per pair (same order as ``df``) and
    one column per available similarity feature plus ``negdiff``, ``lendiff``
    and ``numdiff``.  ``info`` records the features built, the ones skipped and
    why, the LSA size and the GloVe file used.
    """
    cache_csv = Path(cache_csv) if cache_csv else None
    if cache_csv is not None and cache_csv.exists():
        cached = pd.read_csv(cache_csv)
        manifest_ok = True
        mpath = _manifest_path(cache_csv)
        if mpath.exists():
            try:
                man = json.loads(mpath.read_text(encoding='utf-8'))
                manifest_ok = (man.get('version') == CACHE_VERSION
                               and man.get('pair_id_sha256') == _pair_ids_hash(df['pair_ID'].values)
                               and man.get('columns') == [c for c in cached.columns if c != 'pair_ID'])
            except Exception:
                manifest_ok = False
        if manifest_ok and len(cached) == len(df) and (cached['pair_ID'].values == df['pair_ID'].values).all():
            X = cached.drop(columns=['pair_ID'])
            if verbose:
                print('Feature pool loaded from', cache_csv)
            return X, {'built': [c for c in X.columns if c in FAMILY], 'skipped': {},
                       'from_cache': True}
        elif verbose:
            print('Feature pool cache at %s is stale or unverifiable; rebuilding.' % cache_csv)

    train = df.SemEval_set.isin(['TRAIN', 'TRIAL']).values
    fit_mask = (df.SemEval_set == 'TRAIN').values
    trial_mask = (df.SemEval_set == 'TRIAL').values
    y = df.relatedness_score.values.astype(float)
    sA, sB = df.sentence_A.tolist(), df.sentence_B.tolist()
    train_sentences = pd.concat([df.sentence_A[train], df.sentence_B[train]]).drop_duplicates().tolist()
    tokens_all = [w for s in train_sentences for w in content(s)]

    skipped = {}
    nltk_dir = Path(resource_dir) / 'nltk_data'
    nltk_ok, wn = _optional_wordnet(nltk_dir)
    vectors, glove_name = _optional_glove(resource_dir, glove_names)
    if not nltk_ok:
        skipped['stem_nostop, chunk'] = 'NLTK not available'
    if wn is None:
        skipped['wn_overlap, verb_noun'] = 'WordNet not available'
    if vectors is None:
        skipped['glove, glove_idf, glove_align, glove_align_u'] = 'no GloVe file in ' + str(resource_dir)
    if strict and skipped:
        raise RuntimeError('Feature pool incomplete in strict mode: %s' % (skipped,))

    feats = {}

    # ---- v1 lexical -----------------------------------------------------
    if nltk_ok:
        _, stem_set = make_stem_set()
        feats['stem_nostop'] = np.array([jaccard(stem_set(a), stem_set(b)) for a, b in zip(sA, sB)])
    feats['bigram'] = np.array([jaccard(ngram_set(words(a), 2), ngram_set(words(b), 2))
                                for a, b in zip(sA, sB)])
    feats['char3'] = np.array([jaccard(char_ngram_set(a), char_ngram_set(b)) for a, b in zip(sA, sB)])

    # ---- v3: TF-IDF and LSA (k chosen on TRIAL, refit on TRAIN+TRIAL) ----
    vec = fit_tfidf(train_sentences)
    TA, TB = vec.transform(sA), vec.transform(sB)
    feats['tfidf'] = pair_cosine(TA, TB)

    fit_sentences = pd.concat([df.sentence_A[fit_mask], df.sentence_B[fit_mask]]).drop_duplicates().tolist()
    vec_sel = fit_tfidf(fit_sentences)
    M_fit = vec_sel.transform(fit_sentences)
    trial_A = vec_sel.transform(df.sentence_A[trial_mask])
    trial_B = vec_sel.transform(df.sentence_B[trial_mask])
    scores = {}
    for k in LSA_K_CANDIDATES:
        if k >= M_fit.shape[1]:
            continue
        svd_k = TruncatedSVD(n_components=k, random_state=random_state).fit(M_fit)
        c = pair_cosine(svd_k.transform(trial_A), svd_k.transform(trial_B))
        scores[k] = pearson(c, y[trial_mask])
    best_k = max(scores, key=scores.get)
    svd = TruncatedSVD(n_components=best_k, random_state=random_state).fit(vec.transform(train_sentences))
    feats['lsa'] = pair_cosine(svd.transform(TA), svd.transform(TB))

    # ---- v3: WordNet soft overlap ---------------------------------------
    if wn is not None:
        from .wordnet import SoftOverlap
        soft = SoftOverlap(wn, senses_per_word)
        feats['wn_overlap'] = np.array([soft.pair(a, b) for a, b in zip(sA, sB)])

    # ---- v2: Stanza features (local models, cached) ----------------------
    records = None
    if stanza_cache is not None:
        from .stanza import sentence_feature_sets
        try:
            records = _stanza_records(sA + sB, stanza_cache, stanza_model_dir)
        except Exception as exc:
            skipped['lemma, content, noun, verb, chunk, deps, verb_noun'] = \
                'Stanza unavailable (%s)' % type(exc).__name__
    else:
        skipped['lemma, content, noun, verb, chunk, deps, verb_noun'] = 'no Stanza cache given'
    if records is not None:
        parser = None
        if nltk_ok:
            from nltk import RegexpParser
            parser = RegexpParser(r'NP: {<DET|PRON>?<ADV>*<ADJ|NUM>*<NOUN|PROPN>+}')
        sets_A = [sentence_feature_sets(records[s], parser) for s in sA]
        sets_B = [sentence_feature_sets(records[s], parser) for s in sB]
        for name in ['lemma', 'content', 'noun', 'verb', 'chunk', 'deps']:
            feats[name] = np.array([jaccard(a[name], b[name]) for a, b in zip(sets_A, sets_B)])
        if wn is not None:
            from .wordnet import VerbNounScorer
            scorer = VerbNounScorer(wn, senses_per_word)
            feats['verb_noun'] = np.array([scorer.pair(records[a], records[b]) for a, b in zip(sA, sB)])

    # ---- v3 / v3b: GloVe -------------------------------------------------
    if vectors is not None:
        GA = np.vstack([mean_vector(content(s), vectors) for s in sA])
        GB = np.vstack([mean_vector(content(s), vectors) for s in sB])
        feats['glove'] = pair_cosine(GA, GB)
        idf = dict(zip(vec.get_feature_names_out(), vec.idf_))
        cg = CentredGlove(vectors, idf, float(vec.idf_.max()), tokens_all)
        feats['glove_idf'] = pair_cosine(np.vstack([cg.idf_vector(s) for s in sA]),
                                         np.vstack([cg.idf_vector(s) for s in sB]))
        feats['glove_align'] = np.array([cg.align_pair(a, b, True) for a, b in zip(sA, sB)])
        feats['glove_align_u'] = np.array([cg.align_pair(a, b, False) for a, b in zip(sA, sB)])

    # ---- adjustments -----------------------------------------------------
    negdiff = np.array([has_negation(a) != has_negation(b) for a, b in zip(sA, sB)], float)
    nA = np.array([len(content(s)) for s in sA], float)
    nB = np.array([len(content(s)) for s in sB], float)
    lendiff = np.abs(nA - nB) / np.maximum(np.maximum(nA, nB), 1)
    numdiff = np.array([float(numbers(a) != numbers(b)) for a, b in zip(sA, sB)])

    pool = [c for c in FAMILY if c in feats]
    X = pd.DataFrame({**{c: feats[c] for c in pool},
                      'negdiff': negdiff, 'lendiff': lendiff, 'numdiff': numdiff})
    info = {'built': pool, 'skipped': skipped, 'lsa_k': int(best_k), 'glove_file': glove_name,
            'from_cache': False}
    if verbose:
        print('Pool: %d similarity features %s' % (len(pool), pool))
        for what, why in skipped.items():
            print('  skipped %s: %s' % (what, why))
    if cache_csv is not None:
        cache_csv.parent.mkdir(parents=True, exist_ok=True)
        out = X.copy()
        out.insert(0, 'pair_ID', df['pair_ID'].values)
        out.to_csv(cache_csv, index=False)
        _manifest_path(cache_csv).write_text(json.dumps(
            {'version': CACHE_VERSION,
             'pair_id_sha256': _pair_ids_hash(df['pair_ID'].values),
             'columns': list(X.columns)}), encoding='utf-8')
    return X, info

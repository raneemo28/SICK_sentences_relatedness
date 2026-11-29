"""Stanza helpers for the v3 experiments (v3b lemma-string record format).

The v2 notebooks use ``lib.stanza_pipeline`` / ``lib.v2_feature_sets`` whose
records store the head as an integer position.  The v3b / v3c experiments use a
different, self-contained record where each word is ``(lemma, upos, head_lemma,
deprel)`` and the head is the head lemma (or ``'ROOT'``).  Those helpers live
here so the merged v3 notebook can import them without touching the v2 code.

The pipeline reads the local Stanza models only (``package=None`` keeps exactly
the five processors below and ``DownloadMethod.NONE`` never contacts Hugging
Face).
"""
import pickle
from pathlib import Path

PACKAGES_EN = {'tokenize': 'combined_nocharlm', 'mwt': 'combined',
               'pos': 'combined_nocharlm', 'lemma': 'combined_nocharlm',
               'depparse': 'combined_nocharlm'}

NEG_LEMMAS = {'no', 'not', 'nobody', 'nothing', 'never', 'without', 'none',
              "n't", 'nor', 'neither'}
CONTENT_UPOS = {'NOUN', 'PROPN', 'VERB', 'ADJ', 'ADV', 'NUM'}
SKIP_UPOS = {'PUNCT', 'SYM', 'X'}
EXCLUDED_DEPRELS = {'det', 'case', 'aux', 'cc', 'punct', 'mark', 'expl',
                    'cop', 'root', 'discourse'}


def load_pipeline(model_dir=None):
    """English Stanza pipeline from the local models (never downloads)."""
    import stanza
    kwargs = dict(lang='en', package=None, processors=PACKAGES_EN,
                  tokenize_no_ssplit=True, use_gpu=False, verbose=False,
                  download_method=stanza.DownloadMethod.NONE)
    if model_dir:
        kwargs['dir'] = str(model_dir)
    return stanza.Pipeline(**kwargs)


def annotate_sentences(sentences, cache_path, model_dir=None, batch=64):
    """Annotate each distinct sentence once; return {sentence: record}.

    A record is one ``(lemma, upos, head_lemma, deprel)`` tuple per word, with
    the head written as its lemma (``'ROOT'`` for the root).
    """
    import stanza
    cache_path = Path(cache_path)
    cache = pickle.load(open(cache_path, 'rb')) if cache_path.exists() else {}
    todo = [s for s in dict.fromkeys(sentences) if s not in cache]
    if todo:
        print('Annotating %d sentences with Stanza (cached so far: %d)'
              % (len(todo), len(cache)))
        nlp = load_pipeline(model_dir)
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            docs = nlp.bulk_process([stanza.Document([], text=s) for s in chunk])
            for s, d in zip(chunk, docs):
                rec = []
                for sent in d.sentences:
                    for w in sent.words:
                        head = 'ROOT' if not w.head else str(
                            sent.words[w.head - 1].lemma or sent.words[w.head - 1].text).lower()
                        rec.append((str(w.lemma or w.text).lower(), w.upos, head, w.deprel))
                cache[s] = rec
            if (i // batch) % 20 == 0:
                print('  %d / %d' % (min(i + batch, len(todo)), len(todo)))
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(cache, open(cache_path, 'wb'))
    return {s: cache[s] for s in dict.fromkeys(sentences)}


def noun_chunks(rec, chunk_parser):
    """Flat noun phrases from an NLTK RegexpParser over the record's UPOS."""
    if chunk_parser is None:
        return set()
    tagged = [(l, u) for l, u, h, r in rec if u not in SKIP_UPOS]
    out = set()
    for st in chunk_parser.parse(tagged).subtrees(filter=lambda t: t.label() == 'NP'):
        toks = [l for l, u in st.leaves() if u not in ('DET', 'PRON')]
        if toks:
            out.add(' '.join(toks))
    return out


def dep_triples(rec):
    """(head lemma, relation, dependent lemma); passive voice is normalised."""
    out = set()
    for l, u, h, r in rec:
        if u in SKIP_UPOS or h == 'ROOT' or l in NEG_LEMMAS:
            continue
        rel = 'obj' if r == 'nsubj:pass' else 'nsubj' if r == 'obl:agent' else r.split(':')[0]
        if rel not in EXCLUDED_DEPRELS:
            out.add((h, rel, l))
    return out


def sentence_feature_sets(rec, chunk_parser):
    """The v2-style per-sentence feature sets, computed from a v3b record."""
    return {'lemma': {l for l, u, h, r in rec if u not in SKIP_UPOS},
            'content': {l for l, u, h, r in rec if u in CONTENT_UPOS and l not in NEG_LEMMAS},
            'noun': {l for l, u, h, r in rec if u in ('NOUN', 'PROPN')},
            'verb': {l for l, u, h, r in rec if u == 'VERB'},
            'chunk': noun_chunks(rec, chunk_parser),
            'deps': dep_triples(rec)}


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
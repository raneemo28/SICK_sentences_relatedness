"""Stanza pipeline and per-sentence linguistic feature sets (one record format).

Record format: one ``(lemma, upos, head_lemma, deprel)`` tuple per syntactic
word, ``head_lemma == 'ROOT'`` for the root.  ``annotate_sentences`` annotates
each distinct sentence once and caches records as a pickle.
"""
import pickle
from pathlib import Path

from ..constants import CHUNK_PATTERN


PACKAGES_EN = {'tokenize': 'combined_nocharlm', 'mwt': 'combined',
               'pos': 'combined_nocharlm', 'lemma': 'combined_nocharlm',
               'depparse': 'combined_nocharlm'}

NEG_LEMMAS = {'no', 'not', 'nobody', 'nothing', 'never', 'without', 'none',
              "n't", 'nor', 'neither'}
CONTENT_UPOS = {'NOUN', 'PROPN', 'VERB', 'ADJ', 'ADV', 'NUM'}
SKIP_UPOS = {'PUNCT', 'SYM', 'X'}
EXCLUDED_DEPRELS = {'det', 'case', 'aux', 'cc', 'punct', 'mark', 'expl',
                    'cop', 'root', 'discourse'}



def load_pipeline(model_dir=None, download=True):
    """English Stanza pipeline for exactly the five processors in PACKAGES_EN.

    Records use one format everywhere: ``(lemma, upos, head_lemma, deprel)``
    per word, with ``head_lemma == 'ROOT'`` for the root (so records are
    readable and cacheable without Stanza objects).  With ``download=True``
    the models are fetched into ``model_dir`` (or Stanza's default folder)
    when missing; when the local models are already present nothing is
    fetched and the pipeline is built fully offline.
    """
    import stanza
    if model_dir is None and download:
        model_dir = getattr(stanza, 'DEFAULT_MODEL_DIR',
                            str(Path.home() / 'stanza_resources'))
    kwargs = dict(lang='en', package=None, processors=PACKAGES_EN,
                  tokenize_no_ssplit=True, use_gpu=False, verbose=False,
                  download_method=stanza.DownloadMethod.NONE)
    if model_dir:
        kwargs['dir'] = str(model_dir)

    def build():
        return stanza.Pipeline(**kwargs)

    if download and model_dir and not (Path(model_dir) / 'en').is_dir():
        stanza.download('en', model_dir=str(model_dir), package=None,
                        processors=PACKAGES_EN)
    try:
        return build()
    except Exception:
        if not download:
            raise
        stanza.download('en', model_dir=str(model_dir), package=None,
                        processors=PACKAGES_EN)
        return build()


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


def sentence_feature_sets(rec, chunk_parser=None):
    """Per-sentence feature sets computed from a record.

    Keys: lemma, content, noun, verb, chunk, deps (the v3b pool sets), plus
    ``neg`` (a negation lemma is present) and ``n_content`` (content-word
    count, duplicates included) used by the v2 feature table.
    """
    if chunk_parser is None:
        import nltk
        chunk_parser = nltk.RegexpParser(CHUNK_PATTERN)
    content_words = [l for l, u, h, r in rec if u in CONTENT_UPOS and l not in NEG_LEMMAS]
    return {'lemma': {l for l, u, h, r in rec if u not in SKIP_UPOS},
            'content': set(content_words),
            'noun': {l for l, u, h, r in rec if u in ('NOUN', 'PROPN')},
            'verb': {l for l, u, h, r in rec if u == 'VERB'},
            'chunk': noun_chunks(rec, chunk_parser),
            'deps': dep_triples(rec),
            'neg': any(l in NEG_LEMMAS for l, u, h, r in rec),
            'n_content': len(content_words)}

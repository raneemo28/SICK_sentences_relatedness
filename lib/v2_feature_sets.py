"""Per-sentence feature sets for v2 (Stanza + NLTK)."""
import nltk

from .constants import CONTENT_UPOS, NEGATION, DEP_KEEP, CHUNK_PATTERN

_CHUNKER = nltk.RegexpParser(CHUNK_PATTERN)


def noun_chunks(rec):
    """Flat noun phrases from NLTK RegexpParser over UPOS (reference recipe).
    The key of a chunk is its lemmas without determiners."""
    tagged = [(lem, upos) for lem, upos, _, _ in rec]
    if not tagged:
        return set()
    tree = _CHUNKER.parse(tagged)
    chunks = set()
    for node in tree.subtrees(lambda n: n.label() == "NP"):
        key = " ".join(w for w, t in node.leaves() if t != "DET")
        if key:
            chunks.add(key)
    return chunks


def dep_triples(rec):
    """(head lemma, relation, dependent lemma) from Stanza dependencies.
    Passive subjects are read as objects and the passive agent as the subject,
    so 'the dog is chased by the cat' matches 'the cat chases the dog'."""
    triples = set()
    for lem, _, head, rel in rec:
        if head <= 0:
            continue
        if rel == "nsubj:pass":
            base = "obj"
        elif rel == "obl:agent":
            base = "nsubj"
        else:
            base = rel.split(":")[0]
        if base not in DEP_KEEP:
            continue
        head_lemma = rec[head - 1][0]
        if lem in NEGATION or head_lemma in NEGATION:
            continue          # negation is handled by its own adjustment
        triples.add((head_lemma, base, lem))
    return triples


def sentence_feature_sets(rec):
    content = [l for l, u, _, _ in rec if u in CONTENT_UPOS and l not in NEGATION]
    return {
        "lemma": {l for l, u, _, _ in rec if u not in ("PUNCT", "SYM")},
        "content": set(content),
        "noun": {l for l, u, _, _ in rec if u in ("NOUN", "PROPN")},
        "verb": {l for l, u, _, _ in rec if u == "VERB"},
        "chunk": noun_chunks(rec),
        "deps": dep_triples(rec),
        "neg": any(l in NEGATION for l, _, _, _ in rec),
        "n_content": len(content),
    }

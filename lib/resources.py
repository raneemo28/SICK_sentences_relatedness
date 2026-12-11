"""Unified pretrained-vector loading (replaces direct notebook calls).

One entry point for "make sure <name> is on disk and load it":

- ``word2vec-google-news-300`` goes through the resumable downloader +
  SICK-subset filter in ``lib.v4_w2v_download`` (the 1.6 GB gensim download
  was unreliable), then loads the filtered ``.kv``.
- everything else (GloVe sizes) goes through ``lib.v4_embeddings.load_vectors``
  (gensim download once, saved as ``.kv``, memory-mapped thereafter).

``sentences`` is only needed for the word2vec filter step.
"""
from pathlib import Path

from .v4_embeddings import load_vectors

W2V_NAME = 'word2vec-google-news-300'


def ensure_vectors(name, resource_dir, sentences=None):
    """Load gensim model ``name`` from ``resource_dir``, downloading if needed."""
    resource_dir = Path(resource_dir)
    if name == W2V_NAME:
        from .v4_w2v_download import ensure_word2vec
        ensure_word2vec(sentences or [], resource_dir)
    return load_vectors(name, resource_dir, download=True)

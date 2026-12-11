"""Pretrained word vectors and sentence encoding for the neural models.

Tokenizer: ``lib.text.words`` — lowercase letters only, with ``n't`` expanded
to ``not`` so negation stays a visible word.  Stop words and negation words
are kept in the sequence.

Index 0 is PAD (filler), index 1 is UNK (unknown word); every word with a
pretrained vector gets its own row starting at index 2.  With several vector
sets a word's vector is the concatenation (600d for GloVe+word2vec) with zeros
for the part a set does not know.  The vocabulary is built from all sentences
passed in (including TEST in the notebooks) — this only decides which
pretrained rows to load and uses no labels.  A sentence with no tokens becomes
``[UNK]``, so no sequence is ever empty.

Vector loading/downloading also lives here: gensim-cached ``.kv`` loading
(``load_vectors``), the resumable Google-News word2vec download reduced to the
SICK vocabulary (``download_resumable``/``filter_word2vec``/``ensure_word2vec``)
and the unified entry point ``ensure_vectors``.
"""
import gzip
import re
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch
from gensim.models import KeyedVectors

from .text import words


PAD, UNK = 0, 1


def load_vectors(name, resource_dir, download=True):
    """Load ``<resource_dir>/<name>.kv`` or fetch ``name`` with gensim and save it there.

    ``name`` is a gensim-data model name such as ``'glove-wiki-gigaword-300'`` or
    ``'word2vec-google-news-300'``.  The download is large (GloVe-300 about
    380 MB, word2vec about 1.6 GB) and happens only once.
    """
    from gensim.models import KeyedVectors
    path = Path(resource_dir) / (name + '.kv')
    if path.exists():
        return KeyedVectors.load(str(path), mmap='r')
    if not download:
        raise FileNotFoundError('%s not found and download is switched off' % path)
    import gensim.downloader as api
    print('Downloading %s with gensim (one time, this can take a while)...' % name)
    vectors = api.load(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    vectors.save(str(path))
    print('Saved', path)
    return vectors


def download_word2vec(resource_dir):
    """Download the Google News word2vec (300d) model if not already cached.

    Downloads with HTTP Range resume support so an interrupted download does
    not start from zero. Returns the path to the saved .kv file (~1.6 GB).
    """
    import urllib.request
    from gensim.models import KeyedVectors
    name = 'word2vec-google-news-300'
    path = Path(resource_dir) / (name + '.kv')
    if path.exists():
        print('word2vec already cached at', path)
        return str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    url = 'https://github.com/RaRe-Technologies/gensim-data/releases/download/%s/%s.gz' % (name, name)
    gz_path = Path(resource_dir) / (name + '.gz')
    # Resume partial download
    existing = gz_path.stat().st_size if gz_path.exists() else 0
    try:
        while True:
            req = urllib.request.Request(url)
            if existing:
                req.add_header('Range', 'bytes=%d-' % existing)
            try:
                resp = urllib.request.urlopen(req)
            except urllib.error.HTTPError as e:
                if e.code == 416:
                    break
                raise
            with resp:
                if existing and resp.status == 200:
                    existing = 0
                    gz_path.write_bytes(b'')
                    continue
                mode = 'ab' if existing else 'wb'
                with open(gz_path, mode) as f:
                    next_report = existing + 100 * 1024 * 1024
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        existing += len(chunk)
                        if existing >= next_report:
                            print('%.0f / 1662.8 MB downloaded' % (existing / 1e6), flush=True)
                            next_report += 100 * 1024 * 1024
            break
    except Exception:
        raise
    print('Loading word2vec from', gz_path)
    vectors = KeyedVectors.load_word2vec_format(str(gz_path), binary=True)
    vectors.save(str(path))
    try:
        gz_path.unlink()
    except OSError:
        pass
    print('Saved', path)
    return str(path)


def build_embedding(sentences, vector_sets):
    """Vocabulary and frozen embedding matrix for the words of ``sentences``.

    ``vector_sets`` is a list of gensim KeyedVectors.  With one set the matrix
    holds its vectors.  With several, each word's vector is the concatenation of
    its vectors (zeros where one set does not know the word).  Returns
    ``(word2idx, matrix, stats)``; words no set knows are left out of
    ``word2idx`` and are encoded as UNK.
    """
    vocab = sorted({w for s in sentences for w in words(s)})
    known = [w for w in vocab if any(w in kv.key_to_index for kv in vector_sets)]
    dims = [kv.vector_size for kv in vector_sets]
    matrix = np.zeros((len(known) + 2, sum(dims)), dtype=np.float32)
    word2idx = {w: i + 2 for i, w in enumerate(known)}
    for w, i in word2idx.items():
        parts = [kv[w] if w in kv.key_to_index else np.zeros(d, dtype=np.float32)
                 for kv, d in zip(vector_sets, dims)]
        matrix[i] = np.concatenate(parts)
    tokens = [w for s in sentences for w in words(s)]
    stats = {'vocabulary': len(vocab), 'known': len(known),
             'token_coverage': float(np.mean([w in word2idx for w in tokens])),
             'dimension': int(sum(dims)),
             'missing_most_frequent': _most_frequent_missing(tokens, word2idx)}
    return word2idx, matrix, stats


def _most_frequent_missing(tokens, word2idx, top=10):
    counts = {}
    for w in tokens:
        if w not in word2idx:
            counts[w] = counts.get(w, 0) + 1
    return sorted(counts.items(), key=lambda kv: -kv[1])[:top]


def encode_sentence(sentence, word2idx):
    """Token ids of a sentence (UNK for unknown words; never empty)."""
    ids = [word2idx.get(w, UNK) for w in words(sentence)]
    return ids or [UNK]


def pad_batch(id_lists):
    """Pad lists of ids to one (N, L) tensor and return it with the (N,) lengths."""
    lengths = torch.tensor([len(x) for x in id_lists], dtype=torch.long)
    out = torch.full((len(id_lists), int(lengths.max())), PAD, dtype=torch.long)
    for i, ids in enumerate(id_lists):
        out[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    return out, lengths


def make_pair_data(df, word2idx):
    """Encode every pair of ``df``: padded ids and lengths for A and B, targets in [0, 1]."""
    ids_a, len_a = pad_batch([encode_sentence(s, word2idx) for s in df.sentence_A])
    ids_b, len_b = pad_batch([encode_sentence(s, word2idx) for s in df.sentence_B])
    y01 = torch.tensor((df.relatedness_score.values.astype(np.float32) - 1.0) / 4.0)
    return {'ids_a': ids_a, 'len_a': len_a, 'ids_b': ids_b, 'len_b': len_b, 'y01': y01}


# --- word2vec download (resumable, SICK subset) ---

URL = ('https://github.com/RaRe-Technologies/gensim-data/releases/download/'
       'word2vec-google-news-300/word2vec-google-news-300.gz')
SIZE = 1743563840


def download_resumable(dest, url=URL, size=SIZE, retries=50):
    """Download to ``dest``, continuing from the bytes already on disk."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(retries):
        have = dest.stat().st_size if dest.exists() else 0
        if have == size:
            return dest
        if have > size:
            dest.unlink()
            continue
        request = urllib.request.Request(url, headers={'Range': 'bytes=%d-' % have} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                mode = 'ab' if response.status == 206 else 'wb'
                with open(dest, mode) as f:
                    next_report = have + 100e6
                    while True:
                        chunk = response.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        if f.tell() >= next_report:
                            print('%.0f / %.0f MB' % (f.tell() / 1e6, size / 1e6))
                            next_report += 100e6
        except (urllib.error.URLError, OSError) as error:
            print('Connection dropped (%s), resuming...' % error)
    if dest.exists() and dest.stat().st_size == size:
        return dest
    raise RuntimeError('Download incomplete. Run the cell again to resume.')


def filter_word2vec(gz_path, sentences, out_path):
    """Stream the binary file and keep words whose lower-case form occurs in ``sentences``."""
    wanted = set()
    for s in sentences:
        low = s.lower()
        wanted.update(re.findall(r"[a-z0-9]+(?:['-][a-z0-9]+)*", low))
        wanted.update(low.split())
        wanted.update(re.findall(r"[a-z0-9]+|n't|'[a-z]+", low))
    words, vectors = [], []
    with gzip.open(gz_path, 'rb') as f:
        total, dim = map(int, f.readline().split())
        for _ in range(total):
            word = bytearray()
            while True:
                c = f.read(1)
                if c == b' ':
                    break
                if not c:
                    raise RuntimeError('File ended early, delete it and download again.')
                if c != b'\n':
                    word += c
            raw = f.read(4 * dim)
            word = word.decode('utf-8', errors='ignore')
            if word.lower() in wanted:
                words.append(word)
                vectors.append(np.frombuffer(raw, dtype=np.float32))
    kv = KeyedVectors(dim)
    kv.add_vectors(words, np.vstack(vectors))
    kv.save(str(out_path))
    return kv


def ensure_word2vec(sentences, resource_dir):
    """Create ``word2vec-google-news-300.kv`` (SICK subset) if it is missing."""
    resource_dir = Path(resource_dir)
    out = resource_dir / 'word2vec-google-news-300.kv'
    if out.exists():
        print('Found', out)
        return out
    gz = download_resumable(resource_dir / 'word2vec-google-news-300.gz')
    print('Filtering to SICK words (a few minutes)...')
    kv = filter_word2vec(gz, sentences, out)
    print('Saved %s with %d vectors. You can now delete %s.' % (out, len(kv), gz.name))
    return out

# --- unified loading entry point ---

def ensure_vectors(name, resource_dir, sentences=None):
    """Load gensim model ``name`` from ``resource_dir``, downloading if needed."""
    resource_dir = Path(resource_dir)
    if name == W2V_NAME:
        ensure_word2vec(sentences or [], resource_dir)
    return load_vectors(name, resource_dir, download=True)

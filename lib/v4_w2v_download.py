"""Resumable word2vec download that keeps only the words SICK needs."""
import gzip
import re
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from gensim.models import KeyedVectors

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

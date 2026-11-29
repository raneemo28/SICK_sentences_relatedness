"""Stanza pipeline and sentence annotation for v2."""
import pickle
import time
from pathlib import Path

from .constants import PACKAGES_EN


def load_pipeline(model_dir=None, download=True):
    """English Stanza pipeline, configured like the reference notebook.

    model_dir=None uses Stanza's default model folder. If the selected packages
    are missing they are downloaded once (needs a connection on the first run).
    """
    import stanza
    if model_dir is None:
        model_dir = getattr(stanza, "DEFAULT_MODEL_DIR",
                            str(Path.home() / "stanza_resources"))
    model_dir = Path(model_dir)

    def build():
        return stanza.Pipeline(
            lang="en", dir=str(model_dir), package=None,
            processors=PACKAGES_EN, use_gpu=False, download_method=None,
            verbose=False,
            tokenize_no_ssplit=True,   # one SICK sentence = one Stanza sentence
        )

    def fetch():
        import stanza
        stanza.download("en", model_dir=str(model_dir), package=None,
                        processors=PACKAGES_EN)

    if download and not (model_dir / "en").is_dir():
        fetch()
    try:
        return build()
    except (FileNotFoundError, ValueError, RuntimeError):
        if not download:
            raise
        fetch()
        return build()


def _to_record(sentences):
    """Compact record: one (lemma, upos, head, deprel) tuple per syntactic word.

    head is the 1-based position of the head inside the record (0 = root),
    so the record is independent of Stanza objects and can be cached.
    """
    rec, offset = [], 0
    for sent in sentences:
        for w in sent.words:
            head = w.head + offset if w.head else 0
            rec.append(((w.lemma or w.text).lower(), w.upos or "X",
                        head, w.deprel or "dep"))
        offset += len(sent.words)
    return rec


def annotate_sentences(nlp, sentences, batch_size=200, cache_path=None):
    """Annotate every distinct sentence once. Returns {sentence: record}."""
    records = {}
    cache_path = Path(cache_path) if cache_path else None
    if cache_path and cache_path.exists():
        with open(cache_path, "rb") as f:
            records = pickle.load(f)
    todo = [s for s in dict.fromkeys(sentences) if s not in records]
    t0 = time.time()
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        doc = nlp("\n\n".join(batch))
        if len(doc.sentences) == len(batch):
            for s, sent in zip(batch, doc.sentences):
                records[s] = _to_record([sent])
        else:                                  # alignment lost: go one by one
            for s in batch:
                records[s] = _to_record(nlp(s).sentences)
        done = min(start + batch_size, len(todo))
        print(f"\rannotated {done}/{len(todo)} new sentences "
              f"({time.time() - t0:.0f}s)", end="")
    if todo:
        print()
    if cache_path and todo:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(records, f)
    return records

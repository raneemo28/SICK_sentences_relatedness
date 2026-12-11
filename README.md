# SICK Sentence Relatedness

Predicts the SICK relatedness score (1–5) for a sentence pair. The project
evolved through five modelling generations — lexical overlap → linguistic
features → distributional/WordNet fusion → learned linear models → neural
sentence-pair models (Siamese RNN, attention, stacking) — all under one split
protocol: **fit on TRAIN, choose every free parameter on TRIAL, read TEST once**
on the final model.

## Notebooks

Run from the `notebooks/` directory (they add `..` to `sys.path`):

| Notebook | Model | Notes |
|---|---|---|
| `v1_lexical.ipynb` | Lexical Jaccard + n-grams, grid-searched weights + calibration | Baseline features |
| `v2_linguistic.ipynb` | + Stanza linguistic features (lemma/content/noun/verb/chunk/deps/verb_noun) | Needs local Stanza models + NLTK corpora |
| `v3a_toolkit.ipynb` | TF-IDF/LSA cosines, Lesk WordNet + Wu-Palmer, averaged GloVe, grid + calibration | Part A of the v3 experiments |
| `v3b_pool.ipynb` | Pooled v1/v2/v3 features (17) + new GloVe features, greedy selection, fine grid | Part B |
| `v3c_contradiction.ipynb` | Guarded CONTRADICTION candidates (out-of-fold accept/reject) | Part C; rebuilds the v3b baseline |
| `v4a_linear.ipynb` | Learned linear models (OLS/Ridge) + GBM reference on the v3b pool | Replaces grid weights with least squares |
| `v4b_recurrent.ipynb` | Siamese BiRNN over frozen GloVe-300, mean+max pooling | Cell/size chosen on TRIAL |
| `v4c_embeddings.ipynb` | v4b with {GloVe, word2vec, GloVe+word2vec} embeddings | Embedding ablation |
| `v4d_attention.ipynb` | Bahdanau attention pair model — one parameterised notebook | Set `EMBEDDING_MODE` = `glove`/`w2v`/`combination`; run each mode you need |
| `v4e_stacking.ipynb` | Ridge stacking of v4d out-of-fold predictions + surface features | Run v4d first (reads `predictions_v4d_*.npz`) |

**Run order for the full pipeline:** v1 → v2 → v3a → v3b → v3c → v4a → v4b →
v4c → v4d (each `EMBEDDING_MODE`) → v4e.

## Code layout (`lib/`)

```
lib/
├── data.py            load_sick
├── text.py            tokenizers (tokenize / words / content) + stop/negation sets
├── similarity.py      jaccard (explicit empty-set policy), mean_vector, pair_cosine
├── metrics.py         pearson / spearman / rmse / evaluate / worst_errors
├── splits.py          sick_splits(df) — fit/trial/train/test indices + masks
├── config.py          project paths (DATA_PATH, RESOURCE_DIR, caches)
├── search.py          covariance-exact weight grid search + calibration
├── embeddings.py      vocab/PAD/UNK, frozen matrices, vector download + loading
├── linear.py          learned linear models on the feature pool
├── stack.py           surface features + ridge stacking (v4e)
├── select.py          greedy selection, candidate extension, per-label tables
├── experiment.py      shared artefact-saving helpers
├── constants.py       feature-column lists and set definitions
├── features/
│   ├── lexical.py     v1 pair features + feature table + v3 lexical helpers
│   ├── stanza.py      Stanza pipeline (one record format) + feature sets
│   ├── wordnet.py     Lesk/Wu-Palmer, soft overlap, antonyms, verb/noun scorers
│   ├── vectorize.py   TF-IDF/LSA fitting + centred GloVe vectors
│   └── pool.py        the v3b feature pool as one cached function
└── models/
    ├── recurrent.py   Siamese BiRNN pair model + stage-1/refit protocol
    ├── attention.py   Bahdanau attention pair model + OOF protocol
    └── train.py       shared EarlyStopper
```

`import lib` is lazy (PEP 562): the v1–v3 convenience names remain importable
without pulling scipy/Stanza at package import; new code imports the canonical
modules above directly.

## Setup

```bash
python -m pip install -r requirements.txt          # pinned runtime deps (Python 3.12)
python -m pip install -r requirements-dev.txt      # optional: Jupyter only
```

Data: place the SICK TSV at `data/SICK.txt` (git-ignored). Pretrained vectors
are downloaded once into `resources/` as gensim `.kv` files
(`glove-wiki-gigaword-300` ~380 MB; `word2vec-google-news-300` ~1.6 GB, reduced
to the SICK vocabulary). Override with the `S06_RESOURCE_DIR` environment
variable. Stanza models are read from the local model dir (`STANZA_MODEL_DIR`,
default `~/stanza_resources`); feature cells degrade gracefully (skipped
features are reported) when NLTK/WordNet/Stanza/GloVe resources are unavailable.

## Results (TEST, 4,906 pairs)

| Version | Model | Pearson | Spearman | RMSE |
|---|---|---:|---:|---:|
| v1 | Lexical Jaccard, grid weights | 0.664 | 0.661 | 0.758 |
| v2 | + Stanza linguistic features | 0.675 | 0.670 | 0.749 |
| v3a | + TF-IDF/LSA, Lesk+Wu-Palmer, GloVe avg | 0.737 | 0.685 | 0.683 |
| v3b | Pooled features, greedy selection, fine grid | 0.758 | 0.700 | 0.658 |
| v3c | + guarded CONTRADICTION fix (no candidate accepted) | 0.758 | 0.700 | 0.658 |
| v4a | Linear regression on pool (GBM reference: 0.836/0.776/0.553) | 0.768 | 0.711 | 0.646 |
| v4b | Siamese BiRNN, GloVe-300, seed ensemble | 0.855 | 0.795 | 0.637 |
| v4d (glove) | Attention pair model, GloVe-300 | 0.873 | 0.818 | 0.575 |

v4c (embedding ablation), v4d (`w2v`/`combination`) and v4e (stacking) numbers
are produced when those notebooks run; per-version detail is written to
`results_v*.json` / `predictions_*.csv|npz` (git-ignored by default — see
`.gitignore`). The v4d notebook also writes `trial_search_v4d_<tag>.csv` and a
`predictions_v4d_<tag>.config.json` sidecar recording the chosen configuration.

## Protocol & limitations

- TRAIN (4,439 pairs) fits; TRIAL (495 pairs) chooses hyperparameters/cells/epochs via
  early stopping; TRAIN+TRIAL refits; TEST is read once for reporting.
  (Dataset total 9,840 pairs; TRAIN+TRIAL = 4,934, TEST = 4,906.)
- The v4 embedding vocabulary is built from all SICK sentences including TEST.
  This uses no labels — it only decides which pretrained rows to load
  (PAD=0, UNK=1, known words from index 2). Consequence: out-of-vocabulary
  words in new text collapse to UNK.
- Neural training defaults to CPU; pass `device='cuda'` to the v4 training
  functions for GPU. Seeds are fixed per run; seed-ensembles (v4b–v4d) report
  per-seed spread alongside the ensemble score.
- Caches (`cache/`, `resources/`) are regenerable artefacts. The v3b feature
  pool CSV cache carries a `.manifest.json` (content hash + columns + version);
  a mismatch forces a rebuild.

## License

MIT

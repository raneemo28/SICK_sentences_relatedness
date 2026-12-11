"""Project paths and shared experiment defaults.

Replaces the per-notebook ``sys.path.insert`` + ``'../data/SICK.txt'`` +
``os.environ.get('S06_RESOURCE_DIR', '../resources')`` boilerplate.  Paths are
anchored at the project root (parent of ``lib/``) so they work from any CWD;
``S06_RESOURCE_DIR`` still overrides the resources folder.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / 'data' / 'SICK.txt'
RESOURCE_DIR = Path(os.environ.get('S06_RESOURCE_DIR', ROOT / 'resources'))
CACHE_DIR = ROOT / 'cache'
STANZA_CACHE = CACHE_DIR / 'stanza_records.pkl'
STANZA_MODEL_DIR = Path(os.environ.get('STANZA_MODEL_DIR', Path.home() / 'stanza_resources'))

# Shared neural-experiment defaults (v4b/v4c/v4d were consistent on these).
SEEDS_SEARCH = [0, 1, 2]
SEEDS_FINAL = [0, 1, 2, 3, 4]
TRAIN_KW = dict(lr=1e-3, batch_size=32, max_epochs=30, patience=4)

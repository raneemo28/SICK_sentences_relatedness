"""Stacking: a few surface features plus a ridge combiner over out-of-fold predictions."""
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold

NEGATIONS = {'no', 'not', 'nobody', 'none', 'never', 'nothing', 'neither', 'nor', 'without'}
ALPHAS = np.logspace(-3, 2, 11)


def _words(s):
    # v4e surface tokenizer (keeps n't whole for the negation check below);
    # canonical tokenizers live in lib/text.py.
    return re.findall(r"[a-z]+(?:n't)?", s.lower())


def _jaccard(a, b):
    from .similarity import jaccard
    return jaccard(a, b, empty=0.0)


def _trigrams(s):
    s = ' '.join(_words(s))
    return {s[i:i + 3] for i in range(len(s) - 2)}


def surface_features(df, fit_idx):
    """Word overlap, character trigrams, TF-IDF cosine, negation and length difference."""
    both = df.sentence_A.iloc[fit_idx].tolist() + df.sentence_B.iloc[fit_idx].tolist()
    tfidf = TfidfVectorizer().fit(both)
    A, B = tfidf.transform(df.sentence_A), tfidf.transform(df.sentence_B)
    cosine = np.asarray(A.multiply(B).sum(1)).ravel()
    rows = []
    for a, b in zip(df.sentence_A, df.sentence_B):
        wa, wb = _words(a), _words(b)
        neg = [any(w in NEGATIONS or w.endswith("n't") for w in ws) for ws in (wa, wb)]
        rows.append([_jaccard(set(wa), set(wb)), _jaccard(_trigrams(a), _trigrams(b)),
                     float(neg[0] != neg[1]), abs(len(wa) - len(wb)) / max(len(wa), len(wb), 1)])
    return np.column_stack([np.array(rows), cosine])


def ridge_oof(X_train, y_train, X_test, folds=5, seed=0):
    """Out-of-fold predictions on train and a full-train fit for test."""
    oof = np.zeros(len(y_train))
    for rest, held in KFold(folds, shuffle=True, random_state=seed).split(X_train):
        oof[held] = Ridge(alpha=1.0).fit(X_train[rest], y_train[rest]).predict(X_train[held])
    return oof, Ridge(alpha=1.0).fit(X_train, y_train).predict(X_test)


def stack(Z_train, y_train, Z_test):
    """Combine base predictions; the ridge strength is chosen by cross-validation on train."""
    model = RidgeCV(alphas=ALPHAS).fit(Z_train, y_train)
    return np.clip(model.predict(Z_test), 1, 5), model

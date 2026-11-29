"""Step-by-step explanation of one SICK pair for SICK v3."""
import numpy as np
import pandas as pd
from IPython.display import display

from .v3_preprocess import content
from .v3_wordnet import senses, differing_nouns_verbs, ontology_similarity


def explain_pair(i, sA, sB, y, negdiff, vec, X, WORDNET_OK):
    """Print a step-by-step trace of pair i: tokens, TF-IDF weights, senses, Wu-Palmer, feature row."""
    a, b = sA[i], sB[i]
    print('A:', a)
    print('B:', b)
    print('Gold relatedness: %.1f | negation differs: %s' % (y[i], bool(negdiff[i])))
    print('\nContent tokens A:', content(a))
    print('Content tokens B:', content(b))
    names = vec.get_feature_names_out()
    for tag, s in (('A', a), ('B', b)):
        row = vec.transform([s]).toarray()[0]
        nz = row.nonzero()[0]
        print(f'\nTF-IDF weights of {tag} (unit length):')
        display(pd.Series(row[nz], index=names[nz]).sort_values(ascending=False).round(3).to_frame('weight').T)
    if WORDNET_OK:
        rows = []
        for tag, s in (('A', a), ('B', b)):
            for w, syn in senses(s).items():
                rows.append({'sentence': tag, 'word': w, 'lesk sense': syn.name() if syn else None,
                             'pos': syn.pos() if syn else None, 'definition': syn.definition() if syn else None})
        print('\nSenses chosen by Lesk:')
        display(pd.DataFrame(rows))
        da, db = differing_nouns_verbs(a, b)
        print('Differing nouns and verbs in A:', sorted(da), '| in B:', sorted(db))
        pairs = [{'word_A': u, 'word_B': v, 'wup': ontology_similarity(senses(a)[u], senses(b)[v])}
                 for u in sorted(da) for v in sorted(db)]
        if pairs:
            display(pd.DataFrame(pairs).round(3))
    print('\nFeature row:')
    display(X.iloc[[i]].round(3))

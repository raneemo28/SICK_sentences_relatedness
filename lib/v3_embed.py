"""GloVe average-vector similarity for SICK v3."""
import numpy as np


def mean_vector(tokens, vectors):
    """Mean of the GloVe vectors of the tokens (zero vector if none found)."""
    found = [vectors[t] for t in tokens if t in vectors.key_to_index]
    return np.mean(found, axis=0) if found else np.zeros(vectors.vector_size)

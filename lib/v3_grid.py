"""Weight grid construction and chunked grid search (canonical home: ``lib/search.py``)."""
from .search import search_weights as grid_search_weights
from .search import weight_grid

__all__ = ['weight_grid', 'grid_search_weights']

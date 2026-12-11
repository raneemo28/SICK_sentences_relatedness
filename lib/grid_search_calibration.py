"""Grid search for linear calibration to 1-5 scale (canonical home: ``lib/search.py``)."""
from .search import calibrate_linear as grid_search_calibration

__all__ = ['grid_search_calibration']

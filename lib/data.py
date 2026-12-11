"""Read the tab-separated SICK file."""
import pandas as pd


def load_sick(path):
    """Read the tab-separated SICK file."""
    return pd.read_csv(path, sep="\t")

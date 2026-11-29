"""Tokenize sentences for SICK features."""
import re


def tokenize(s):
    """Lowercase words, keeping contractions whole."""
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", s.lower())

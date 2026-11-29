"""Character trigram extraction."""


def char_trigrams(s):
    return [s[i:i + 3] for i in range(len(s) - 2)]

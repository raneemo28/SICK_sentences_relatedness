"""Text preprocessing for SICK v3 (content tokens, negation marker)."""
import re


STOP = {'a', 'an', 'the', 'of', 'on', 'by', 'in', 'to', 'and', 'is', 'was', 'we', 'at',
        'are', 'were', 'be', 'been', 'being', 'it', 'its', 'with', 'for', 'from', 'as',
        'that', 'this', 'there', 'some', 'his', 'her', 'their', 'has', 'have', 'while',
        'do', 'does', 'did', 'who', 'which', 's', 'ca', 'wo'}
NEG_WORDS = {'no', 'not', 'nobody', 'nothing', 'never', 'without', 'none'}


def words(text):
    """Lowercase tokens; expand n't to ' not' so negation stays a visible word."""
    text = re.sub(r"n't\b", ' not', text.lower())
    return re.findall(r'[a-z]+', text)


def content(text):
    """Content words: stop words and negation words removed."""
    return [w for w in words(text) if w not in STOP and w not in NEG_WORDS]


def has_negation(text):
    """True if the sentence contains a negation word."""
    return any(w in NEG_WORDS for w in words(text))

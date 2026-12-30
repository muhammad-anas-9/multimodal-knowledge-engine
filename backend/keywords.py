"""Keyword side of the search: turns text into weighted words for Qdrant.

Search by meaning is weak on names, codes and exact numbers. Matching the words
themselves covers those. The weights are BM25 (a word counts more when it's
frequent in a passage, less when the passage is long); Qdrant adds the rest at
query time, so words that are rare in the user's documents count most.
"""

from __future__ import annotations

import re
import zlib
from collections import Counter

from py_rust_stemmers import SnowballStemmer
from qdrant_client import models

# Codes such as RE-2026-0207, KX-4170, 192.168.77.1 and 1.060,00 stay in one piece.
_WORD = re.compile(r"\w+(?:[-.,/:]\w+)*")
_PART = re.compile(r"\w+")
_STEMMERS = (SnowballStemmer("german"), SnowballStemmer("english"))
_K1, _B, _AVERAGE_WORDS = 1.2, 0.75, 120

# Words that say nothing about the topic, in the two languages with stemming.
_STOPWORDS = frozenset(
    """
    a about after all also am an and any are as at be because been before being but by can could did do does doing down
    during each for from further get had has have having he her here hers him his how i if in into is it its just me
    more most my no nor not now of off on once only or other our out over own same she should so some such than that
    the their them then there these they this those through to too under until up very was we were what when where
    which while who whom why will with would you your
    aber alle allem allen aller alles als also am an andere anderen auch auf aus bei beim bekomme bin bis bist da damit
    dann darf das dass dein deine dem den denn der des dessen dich die dies diese diesem diesen dieser dieses dir doch
    dort du durch ein eine einem einen einer eines er es etwas euch euer eure für gegen gibt hab habe haben hat hatte
    hier hin ich ihm ihn ihnen ihr ihre ihrem ihren ihrer im in ins ist ja jede jedem jeden jeder jedes kann kannst kein
    keine können könnte machen man mein meine meinem meinen meiner mich mir mit muss müssen nach nicht nichts noch nun
    nur ob oder ohne sehr sein seine seinem seinen seiner sich sie sind so soll sollen sollte über um und uns unser
    unsere unter viel viele vom von vor war waren warum was weil welche welchem welchen welcher welches wem wen wenn wer
    werden wie wieder will wir wird wirst wo wofür wurde wurden zu zum zur zwischen
    """.split()
)


def _terms(text: str) -> list[str]:
    terms: list[str] = []
    for match in _WORD.finditer(text.lower()):
        word = match.group()
        parts = _PART.findall(word)
        if len(parts) > 1:
            terms.append(word)
        for part in parts:
            if part in _STOPWORDS or (len(part) == 1 and not part.isdigit()):
                continue
            # The language isn't known, so index both stems. They're usually the same.
            terms.extend({stemmer.stem_word(part) for stemmer in _STEMMERS})
    return terms


def _sparse(weights: dict[str, float]) -> models.SparseVector:
    merged: dict[int, float] = {}
    for term, weight in weights.items():
        key = zlib.crc32(term.encode())
        merged[key] = max(merged.get(key, 0.0), weight)
    return models.SparseVector(indices=list(merged), values=list(merged.values()))


def passage_vector(text: str) -> models.SparseVector:
    counts = Counter(_terms(text))
    length = 1 - _B + _B * sum(counts.values()) / _AVERAGE_WORDS
    return _sparse({term: n * (_K1 + 1) / (n + _K1 * length) for term, n in counts.items()})


def query_vector(text: str) -> models.SparseVector:
    return _sparse(dict.fromkeys(_terms(text), 1.0))

"""Small BM25 keyword search. Used only when the model cannot be reached."""

import math
import re
from collections import Counter

from app.catalog import Assessment, Catalog

STOPWORDS = set(
    "a about actually add an and any are as assess assessment assessments at be been can candidate "
    "candidates do does for from give good have help hire hiring how i in is it just level like me "
    "my need new no not of on or our people please recommend role should solution some test testing "
    "tests that the their them they this to use want we what which who will with work years you".split()
)
K1, B = 1.5, 0.75
NAME_WEIGHT = 3


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9+#]+", text.lower()) if t not in STOPWORDS]


class KeywordSearch:
    def __init__(self, catalog: Catalog):
        self.items = catalog.items
        self.docs = [
            Counter(tokenize(f"{item.name} " * NAME_WEIGHT + item.description))
            for item in self.items
        ]
        self.lengths = [sum(doc.values()) for doc in self.docs]
        self.average = sum(self.lengths) / len(self.lengths)
        seen_in = Counter(term for doc in self.docs for term in doc)
        self.idf = {
            term: math.log(1 + (len(self.docs) - n + 0.5) / (n + 0.5)) for term, n in seen_in.items()
        }

    def top(self, query: str, limit: int) -> list[Assessment]:
        terms = set(tokenize(query))
        scored = []
        for item, doc, length in zip(self.items, self.docs, self.lengths):
            norm = K1 * (1 - B + B * length / self.average)
            score = sum(
                self.idf[t] * doc[t] * (K1 + 1) / (doc[t] + norm) for t in terms if t in doc
            )
            if score > 0:
                scored.append((score, item))
        scored.sort(key=lambda pair: -pair[0])
        return [item for _, item in scored[:limit]]

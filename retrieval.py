"""Unscored index inputs for student retrieval policies."""
from collections import Counter, defaultdict
import re

import numpy as np


IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|[0-9]+")
PIECE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+")


def terms(text):
    for token in IDENTIFIER.findall(text):
        yield token.casefold()
        for part in PIECE.findall(token.replace("_", " ")):
            if part.casefold() != token.casefold():
                yield part.casefold()


class IndexView:
    def __init__(self, ids, vectors, postings, lengths, encode_query):
        self.ids = tuple(ids)
        self.vectors = vectors
        self.vectors.setflags(write=False)
        self.postings = postings
        self.doc_lengths = np.asarray(lengths)
        self.doc_lengths.setflags(write=False)
        self.avg_doc_length = float(self.doc_lengths.mean())
        self.encode_query = encode_query
        self.terms = terms

    @classmethod
    def build(cls, documents, vectors, encode_query):
        postings = defaultdict(list)
        lengths = []
        for row, doc in enumerate(documents):
            counts = Counter(terms(doc["title"] + "\n" + doc["text"]))
            lengths.append(sum(counts.values()))
            for token, count in counts.items():
                postings[token].append((row, count))
        return cls([doc["id"] for doc in documents], vectors,
                   {token: tuple(hits) for token, hits in postings.items()}, lengths, encode_query)

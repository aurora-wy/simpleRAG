"""PJ2 §2.1: single-round retrieval. Run with --policy phase2/solution.py."""
import math

import numpy as np


def split(document, token_starts, config):
    """Only --suite chunking needs a splitter. This baseline uses prebuilt passages."""
    raise NotImplementedError("The separate section 2.3 chunking experiment is pending.")


def _bm25(query, index, k, config):
    """Score distinct query terms once. Unmatched documents do not receive votes."""
    k1 = config.get("k1", 1.2)
    b = config.get("b", 0.75)
    n = len(index.ids)
    if not n or not index.avg_doc_length:
        return []
    norm = k1 * (1 - b + b * index.doc_lengths / index.avg_doc_length)
    scores = np.zeros(n, dtype=np.float64)
    for term in dict.fromkeys(index.terms(query)):
        hits = index.postings.get(term, ())
        if not hits:
            continue
        df = len(hits)
        idf = math.log1p((n - df + 0.5) / (df + 0.5))
        rows, tf = np.asarray(hits, dtype=np.int64).T
        scores[rows] += idf * tf * (k1 + 1) / (tf + norm[rows])
    # Original corpus order breaks ties for both single retrievers.
    order = np.argsort(-scores, kind="stable")[:k]
    return [index.ids[i] for i in order if scores[i] > 0]


def _dense(query, index, k):
    """The course E5 encoder has already normalized both sides."""
    scores = index.vectors @ index.encode_query(query)
    return [index.ids[i] for i in np.argsort(-scores, kind="stable")[:k]]


def _rrf(sparse, dense, k, config):
    """Each route votes only for its own top k. Break fused ties by passage ID."""
    c = config.get("rrf_c", 60)
    votes = {}
    for ranking, weight in ((sparse, config.get("bm25_weight", 1.0)), (dense, 1.0)):
        for rank, pid in enumerate(ranking, start=1):
            votes[pid] = votes.get(pid, 0.0) + weight / (c + rank)
    return sorted(votes, key=lambda pid: (-votes[pid], pid))[:k]


def retrieve(query, index, k, config):
    """Called by tools.search. Return at most k distinct passage IDs."""
    route = config.get("retriever", "rrf")
    if route == "bm25":
        return _bm25(query, index, k, config)
    if route == "dense":
        return _dense(query, index, k)
    if route == "rrf":
        return _rrf(_bm25(query, index, k, config), _dense(query, index, k), k, config)
    raise ValueError(f"Unknown retriever: {route}")


def select(question, candidates, tools, config):
    """Keep whole passages in rank order. A long passage need not block a short one."""
    selected = []
    for pid in candidates:
        trial = selected + [pid]
        if tools.count_context(trial) <= tools.context_budget:
            selected.append(pid)
    return selected


def solve(question, tools, config):
    """Use the framework wrappers so the trace includes search and selection."""
    candidates = tools.search(question, config.get("top_k", 32))
    return tools.select(question, candidates)

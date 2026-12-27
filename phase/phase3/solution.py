"""PJ2 sections 2.1-2.2: single-round retrieval, reranking and context selection."""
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


def _ranked(question, candidates, tools, config):
    """Keep whole passages in rank order. A long passage need not block a short one."""
    selected = []
    for pid in candidates:
        trial = selected + [pid]
        if tools.count_context(trial) <= tools.context_budget:
            selected.append(pid)
    return selected



def _diverse(candidates, tools, config):
    """Protect the first feasible hit. Reconsider remaining hits after each addition."""
    if not candidates:
        return []
    lengths = np.array([d["tokens"] for d in tools.describe(candidates)], dtype=float)
    vectors = tools.vectors(candidates)
    sims = np.clip(vectors @ vectors.T, -1.0, 1.0)
    floor = config["similarity_floor"]
    penalty = config["duplicate_penalty"]
    alpha = config["length_power"]
    if not (0 <= floor < 1 and 0 <= penalty <= 1 and alpha >= 0):
        raise ValueError("Invalid diversity parameters")

    # Estimated costs affect the preference, never the hard token limit.
    factor = np.clip(np.median(lengths) / np.maximum(lengths, 1), 0.5, 2.0) ** alpha
    base = factor / np.sqrt(np.arange(1, len(candidates) + 1))
    chosen = []
    remaining = list(range(len(candidates)))
    while remaining:
        if chosen:
            max_cos = sims[:, chosen].max(axis=1)
            duplicate = np.clip((max_cos - floor) / (1 - floor), 0, 1)
            score = base * (1 - penalty * duplicate)
            order = sorted(remaining, key=lambda i: (-score[i], i))
        else:
            order = list(remaining)
        for i in order:
            remaining.remove(i)
            # Same final display order as the baseline, including citation numbers.
            trial = sorted(chosen + [i])
            ids = [candidates[j] for j in trial]
            if tools.count_context(ids) <= tools.context_budget:
                chosen = trial
                break
    return [candidates[i] for i in chosen]


def select(question, candidates, tools, config):
    mode = config.get("selection", "rank")
    if mode == "rank":
        return _ranked(question, candidates, tools, config)
    if mode == "diverse":
        return _diverse(candidates, tools, config)
    raise ValueError(f"Unknown selection mode: {mode}")


def solve(question, tools, config):
    candidates = tools.search(question, config.get("top_k", 32))
    if config.get("rerank", False) and candidates:
        scores = tools.rerank_scores(question, candidates)
        # Python's stable sort preserves RRF order for tied logits.
        pairs = zip(candidates, scores, strict=True)
        candidates = [pid for pid, _ in sorted(pairs, key=lambda pair: -pair[1])]
    return tools.select(question, candidates)

"""Source-coordinate handling and evidence scoring shared by all splitters."""
from collections import defaultdict


def build_chunks(documents, tokenizer, split, config):
    chunks = []
    total = indexed = 0
    for doc in documents:
        text = doc["text"]
        offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                            verbose=False)["offset_mapping"]
        starts = tuple(start for start, _ in offsets)
        total += len(starts)
        intervals = list(split(dict(doc), starts, config))
        if len(intervals) != len(set(map(tuple, intervals))):
            raise ValueError(f"{doc['id']}: duplicate intervals")
        covered = 0
        for start, end in sorted(intervals):
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
                raise ValueError(f"{doc['id']}: interval outside document")
            if start > covered:
                raise ValueError(f"{doc['id']}: splitter leaves a gap at character {covered}")
            covered = max(covered, end)
            passage = text[start:end]
            indexed += len(tokenizer.encode(passage, add_special_tokens=False, verbose=False))
            chunks.append({"id": f"{doc['id']}#{start}:{end}", "source": doc["id"],
                           "title": doc["title"], "url": doc["url"], "text": passage,
                           "start": start, "end": end})
        if covered != len(text):
            raise ValueError(f"{doc['id']}: splitter does not cover the end of the document")
    return chunks, {"documents": len(documents), "passages": len(chunks),
                    "source_tokens": total, "indexed_tokens": indexed,
                    "indexed_to_source_tokens": indexed / max(total, 1)}


def interval_found(interval, spans):
    point = interval["start"]
    for start, end in spans.get(interval["source"], ()):
        if start > point:
            break
        point = max(point, end)
        if point >= interval["end"]:
            return True
    return False


def evidence_hits(evidence, chunks):
    spans = defaultdict(list)
    for chunk in chunks:
        spans[chunk["source"]].append((chunk["start"], chunk["end"]))
    for ranges in spans.values():
        ranges.sort()
    return [any(interval_found(x, spans) for x in alternatives) for alternatives in evidence]


def intact(evidence, chunks):
    sources = defaultdict(list)
    for chunk in chunks:
        sources[chunk["source"]].append((chunk["start"], chunk["end"]))
    return [any(start <= span["start"] and end >= span["end"]
                for span in alternatives for start, end in sources.get(span["source"], ()))
            for alternatives in evidence]



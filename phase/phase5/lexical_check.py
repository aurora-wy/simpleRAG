"""Diagnostic on known API names. No model, no policy routing, no official score."""
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run
from retrieval import IndexView


def main():
    p = run.load_policy(ROOT / "phase5/solution.py")
    corpora, items, labels, _ = run.load_suite(ROOT / "data", "investigation")
    docs = corpora["godot"]
    by_id = {d["id"]: d for d in docs}
    ix = IndexView.build(docs, np.empty((len(docs), 0)), None)
    # Search every candidate extracted from question text before examining any references.
    results = {}
    for item in items:
        for word in re.findall(r"\b[A-Z][A-Za-z0-9_]{2,}\b", item["question"]):
            if word not in results:
                results[word] = [p._bm25(word + tail, ix, 512, {}) for tail in ("", " migration guide")]
    # Retrospective rank conditional on having picked the right name. Never fed to solve().
    print("case\tAPI in question\tbare rank\tguided rank")
    for item in items:
        words = set(re.findall(r"\b[A-Z][A-Za-z0-9_]{2,}\b", item["question"]))
        for g in labels[item["id"]]["evidence"]:
            if "upgrading_to_godot_4" not in g["source"]:
                continue
            for pid in g["supports"]:
                fields = by_id[pid]["text"].strip().strip("|").split("|")
                if len(fields) < 2 or fields[0].strip() not in words:
                    continue
                x = fields[0].strip()
                ranks = [next((j for j,k in enumerate(ids,1) if k in g["supports"]), ">512")
                         for ids in results[x]]
                print(item["id"], x, *ranks, sep="\t")
                break


if __name__ == "__main__":
    main()

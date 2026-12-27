"""Read the evidence and trace of one public case from one run."""
import argparse
import json
from pathlib import Path

from run import HERE, load_suite, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory with one summary and trace")
    parser.add_argument("case")
    parser.add_argument("--show-text", action="store_true")
    args = parser.parse_args()
    meta = read_json(args.run / "summary.json")["metadata"]
    suite = meta["suite"]
    rows = (json.loads(line) for line in (args.run / "traces.jsonl").read_text().splitlines())
    row = next((row for row in rows if row["id"] == args.case), None)
    if row is None:
        parser.error("case is absent from this run")
    source, questions, labels, _ = load_suite(HERE / "data", suite)
    question = next(q for q in questions if q["id"] == args.case)
    docs = {doc["id"]: doc for doc in (source if suite == "chunking" else source[question["domain"]])}

    print(question["question"])
    print(f"\n{meta['tag']}  候选 {row['pool_coverage']:.1%}  入窗 {row['coverage']:.1%}")
    groups = labels[args.case]["evidence"]
    print("证据要点", [group.get("requirement", group["supports"]) for group in groups]
          if suite != "chunking" else groups)
    for i, (search, hits) in enumerate(zip(row["searches"], row["round_evidence_hits"]), 1):
        print(f"第 {i} 轮检索", search["query"], "累计命中", hits)
        if "novel_evidence_by_round" in row:
            print("本轮新证据要点", row["novel_evidence_by_round"][i - 1])
        print("候选", ", ".join(search["hits"]))
    for ids in row["reads"]:
        print("实际读取", ", ".join(ids) or "空")
    for call in row["calls"]:
        print(call["phase"], call.get("finish_reason", "unknown"),
              f"{call['output_tokens']} token", call["text"])
    for key in row["selected"]:
        if suite == "chunking":
            source_id, interval = key.rsplit("#", 1)
            start, end = map(int, interval.split(":"))
            doc = docs[source_id]
            text = doc["text"][start:end]
        else:
            doc = docs[key]
            text = doc["text"]
        print("入窗片段", key, doc["url"])
        if args.show_text:
            print(doc["title"], text, sep="\n")
    if row["prediction"]:
        print("解析后答案", row["prediction"])
    if row["error"]:
        print("执行异常", row["error"])


if __name__ == "__main__":
    main()

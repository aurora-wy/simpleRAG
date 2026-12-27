"""Blind review helpers for section 2.2, kept out of the retrieval policy."""
import csv
import json
import random
from pathlib import Path


HEADER = ["题号", "要点", "回答代号", "正确_0或1", "引用支持_0或1", "原文片段ID", "判断依据"]


def sample(left, right):
    # Read only IDs, kind and selected passage membership before choosing questions.
    pool = sorted(q for q, row in left.items() if row["kind"] == "freshstack")
    changed = [q for q in pool if set(left[q]["selected"]) != set(right[q]["selected"])]
    same = [q for q in pool if q not in changed]
    selected = changed[:2] + same[:2]
    selected += [q for q in pool if q not in selected][:4-len(selected)]
    if len(selected) < 4:
        raise ValueError("Insufficient freshstack questions")
    return sorted(selected)


def prepare(root, folder, left, right):
    chosen = sample(left, right)
    if folder.exists():
        print("Keeping previous review files unchanged:", folder)
        return
    folder.mkdir(parents=True)
    def data(name):
        return json.loads((root / "data" / name).read_text(encoding="utf-8"))
    pub = data("public.json")
    questions = {q["id"]:q for q in pub["questions"]}
    labels = {q["id"]:q for q in data("public_labels.json")}
    rows, key = [], {}
    for q in chosen:
        info = questions[q]
        docs = {d["id"]: d for d in pub["corpora"][info["domain"]]}
        groups = labels[q]["evidence"]
        methods = ["rank", "diverse"]
        random.SystemRandom().shuffle(methods)
        key[q] = dict(zip("AB", methods))
        notes = [q, info["question"], "判定要点"]
        refs = []
        for i,g in enumerate(groups,1):
            notes.append(f"{i}. {g['requirement']}")
            refs.extend(g["supports"])
        for alias, mode in key[q].items():
            entry = (left if mode == "rank" else right)[q]
            pred = entry["prediction"]
            text = pred["answer"] if pred["format_valid"] else entry["calls"][-1]["text"]
            notes += ["", "回答 " + alias, text, "引用 " + str(pred["citations"])]
            refs.extend(pred["citations"])
            for i,g in enumerate(groups,1):
                rows.append([q, f"{i}. {g['requirement']}", alias, "", "", "", ""])
        notes += ["","核验用原文（参考证据及 A、B 引用的并集）"]
        for pid in dict.fromkeys(refs):
            if pid in docs:
                d = docs[pid]
                notes.extend(["",pid,d["title"],d["url"],d["text"]])
            else:
                notes.append("无效引用 " + str(pid))
        (folder / (q + ".txt")).write_text("\n".join(notes), encoding="utf-8")
    with (folder / "answer_review.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w=csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    sealed = {"key":key, "rows":[r[:3] for r in rows]}
    (folder / "open_after_scoring.json").write_text(json.dumps(sealed,ensure_ascii=False),encoding="utf-8")


def reveal(folder):
    with (folder / "answer_review.csv").open(encoding="utf-8-sig", newline="") as f:
        header,*rows = list(csv.reader(f))
    if header != HEADER or not rows or any(len(r)!=7 or r[3] not in ("0","1")
            or r[4] not in ("0","1") or not r[5].strip() or not r[6].strip() for r in rows):
        raise ValueError("请先完成两项 0/1 评分、原文片段 ID 和判断依据。")
    sealed=json.loads((folder / "open_after_scoring.json").read_text(encoding="utf-8"))
    if sorted(r[:3] for r in rows) != sorted(sealed["rows"]):
        raise ValueError("抽审表缺行、重复，或前三列被修改。")
    key=sealed["key"]
    results=[]
    for mode in ["rank","diverse"]:
        marked=[r for r in rows if key[r[0]][r[2]]==mode]
        n=len(marked)
        acc=sum(int(r[3]) for r in marked)/n
        support=sum(int(r[4]) for r in marked)/n
        print(f"{mode}: n={n}, accuracy={acc:.2%}, support={support:.2%}")
        results.append([mode,n,acc,support])
    print(key)
    with (folder / "review_summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
        csv.writer(f).writerows([["method","points","accuracy","citation_support"],*results])

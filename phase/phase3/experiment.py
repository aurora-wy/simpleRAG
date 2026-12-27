"""Run §2.2 from PJ2. Analysis and label access stay outside solution.py."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "runs/core/rrf"
OUT = ROOT / "runs/phase3"
POLICY = HERE / "solution.py"
CONDITIONS = [("rank", 2000), ("diverse", 2000), ("rank", 650), ("diverse", 650)]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(p, header, rows):
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def config(mode):
    return HERE / "configs" / (mode + ".json")


def load(folder, mode, budget, n=80):
    summary = read(folder / "summary.json")
    m = summary["metadata"]
    a = summary["results"]["all"]
    check(m["suite"] == "core" and m["answer"] == "all" and m["device"] == "cuda"
          and m["budget_profile"] == "standard" and m["context_budget"] == budget
          and m["answer_tokens"] == 120 and m["answer_style"] == "short"
          and m["config"] == read(config(mode)), f"{folder}: unexpected config or budget")
    check(a["n"] == m["question_count"] == m["answer_count"] == n and a["errors"] == 0,
          f"{folder}: expected {n} questions, {n} scheduled answers and zero errors")
    if mode != "rrf":
        check(m["policy_sha256"] == sha(POLICY), f"{folder}: policy changed; keep old output separately")
    rows = [json.loads(s) for s in (folder / "traces.jsonl").read_text(encoding="utf-8").splitlines()]
    d = {r["id"]: r for r in rows}
    check(len(d) == len(rows) == n, f"{folder}: missing/duplicate trace")
    for q, r in d.items():
        tag = f"{folder.name} {q}"
        check(r["error"] is None and r["prediction"] is not None and r["search_count"] == 1
              and len(r["searches"]) == len(r["selections"]) == 1
              and r["candidate_calls"] == r["searches"][0]["k"] == 32, tag)
        hits = r["searches"][0]["hits"]
        check(len(set(hits)) == len(hits) == 32, tag + ": candidate count")
        if mode == "rrf":
            check(not r["reranks"] and r["rerank_pairs"] == 0, tag)
            order = hits
        else:
            check(r["rerank_pairs"] == 32 and len(r["reranks"]) == 1, tag)
            rr = r["reranks"][0]
            check(rr["ids"] == hits and len(rr["scores"]) == 32, tag + ": rerank input")
            order = sorted(hits, key=dict(zip(hits, rr["scores"])).get, reverse=True)
        selected = r["selected"]
        check(r["selections"][0] == {"input":order, "output":selected}
              and selected == [i for i in order if i in selected]
              and selected and 0 < r["context_tokens"] <= budget, tag + ": selection")
    return m, a, d


def baseline():
    m, a, d = load(BASE, "rrf", 2000)
    for name in ("public.json", "public_labels.json"):
        check(m["dataset"][name] == sha(ROOT / "data" / name), "Data mismatch: " + name)
    if (ROOT / "phase2/solution.py").exists():
        check(m["policy_sha256"] == sha(ROOT / "phase2/solution.py"), "Phase 2 source changed")
    print("Validated existing RRF baseline (80/80).", flush=True)
    return m, a, d


def launch(mode, budget, smoke=False):
    name = f"{mode}_{budget}"
    folder = OUT / name
    if not smoke and folder.exists():
        print("Validating existing", folder, flush=True)
        return load(folder, mode, budget)
    cmd = ["run.py", "--suite", "core", "--device", "cuda", "--policy", "phase3/solution.py",
           "--config", f"phase3/configs/{mode}.json", "--context-budget", str(budget),
           "--answer", "all", "--tag", "phase3-smoke" if smoke else name]
    if smoke:
        cmd += ["--limit", "3"]
    else:
        cmd += ["--output", f"runs/phase3/{name}"]
    print("python " + shlex.join(cmd), flush=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
               PYTHONHASHSEED="0")
    subprocess.run([sys.executable, "-u"] + cmd, cwd=ROOT, env=env, check=True)
    if not smoke:
        return load(folder, mode, budget)


def compare(base, cur, ref, name):
    m, _, rows = cur
    for k in ("dataset", "models", "limits", "answer_style", "answer_tokens"):
        check(m[k] == base[0][k], name + ": mismatch " + k)
    check(rows.keys() == base[2].keys(), "Question ID mismatch")
    for q, r in rows.items():
        b = base[2][q]
        check(r["searches"] == b["searches"] and r["round_evidence_hits"] == b["round_evidence_hits"],
              f"{name} {q}: changed RRF candidates")
        if ref:
            check(r["selections"][0]["input"] == ref[2][q]["selections"][0]["input"],
                  f"{name} {q}: different reranked sequence")
    print(name, "80/80 identical RRF lists; rerank order verified.", flush=True)


def report(runs):
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = ["pool_coverage", "coverage", "complete", "citation_coverage", "citation_valid",
               "answer_format_valid", "answer_hit_limit", "context_tokens", "rerank_pairs"]
    table(OUT / "comparison.csv", ["method", "n", "errors", *metrics],
          ([name, a["n"], a["errors"], *[a[k]["mean"] for k in metrics]] for name, (_, a, _) in runs.items()))
    groups = [("rrf_2000", "rank_2000"), ("rank_2000", "diverse_2000"), ("rank_650", "diverse_650")]
    differences = []
    for left, right in groups:
        gains = losses = 0
        for q, before in runs[left][2].items():
            after = runs[right][2][q]
            a, b = before["selected_evidence_hits"], after["selected_evidence_hits"]
            gain = [i for i,(x,y) in enumerate(zip(a,b),1) if y and not x]
            loss = [i for i,(x,y) in enumerate(zip(a,b),1) if x and not y]
            gains += len(gain)
            losses += len(loss)
            differences.append([left, right, q, before["kind"], before["coverage"], after["coverage"],
                                json.dumps(gain), json.dumps(loss), before["context_tokens"], after["context_tokens"]])
        print(f"{left} -> {right}: +{gains} recovered, -{losses} lost (evidence points)")
    table(OUT / "paired.csv", ["from","to","id","kind","coverage_before","coverage_after",
          "gained_points","lost_points","tokens_before","tokens_after"], differences)
    labels = {r["id"]:r for r in read(ROOT / "data/public_labels.json")}
    changes = []
    for q, r in runs["rrf_2000"][2].items():
        post = runs["rank_2000"][2][q]
        for i, group in enumerate(labels[q]["evidence"], 1):
            for pid in group["supports"]:
                if pid not in r["searches"][0]["hits"]:
                    continue
                def state(row):
                    return [row["selections"][0]["input"].index(pid)+1, int(pid in row["selected"]),
                            int(pid in row["prediction"]["citations"])]
                changes.append([q, i, pid, *state(r), *state(post)])
    table(OUT / "ranks.csv", ["id","point","passage","rrf_rank","in_before","cited_before",
                             "new_rank","in_after","cited_after"], changes)
    (OUT / "checks.txt").write_text(
        "All five conditions: same 80 IDs and 32 ordered RRF hits per question.\n"
        "All four reranked conditions: identical selections[].input for 80/80.\n"
        "Both selection methods: final lists are ordered subsequences within their budgets.\n",
        encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["smoke", "run", "audit", "reveal"])
    action = ap.parse_args().action
    if action == "reveal":
        from review import reveal
        reveal(OUT / "review")
        return
    base = baseline()
    if action == "smoke":
        launch("diverse", 650, smoke=True)
        return
    runs = {"rrf_2000": base}
    for mode, budget in CONDITIONS:
        name = f"{mode}_{budget}"
        cur = launch(mode, budget) if action == "run" else load(OUT / name, mode, budget)
        compare(base, cur, runs.get("rank_2000"), name)
        runs[name] = cur
    from review import prepare
    prepare(ROOT, OUT / "review", runs["rank_650"][2], runs["diverse_650"][2])
    report(runs)
    print("DONE. See runs/phase3/comparison.csv, paired.csv, ranks.csv and review/.")


if __name__ == "__main__":
    main()

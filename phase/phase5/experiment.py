"""Phase 5: run the unchanged course evaluator, then verify and compare its traces."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
from statistics import mean
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "runs/phase5"
POLICY = HERE / "solution.py"
os.environ.update(HF_HUB_OFFLINE="1", PYTHONHASHSEED="0", OMP_NUM_THREADS="2",
                  OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
sys.path.insert(0, str(ROOT))
import run

policy = run.load_policy(POLICY)
FORMAL = [(suite, route) for suite in ("incidents", "core") for route in "ABC"]
PROBE = [("investigation", "B"), ("investigation", "bare"), ("investigation", "focus"),
         ("core", "bare"), ("core", "focus")]
COUNTS = {"incidents": 12, "core": 80, "investigation": 24}


def require(test, msg):
    if not test:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def table(name, rows):
    if not rows:
        return
    with (OUT / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def config(route):
    return HERE / "configs" / (route + ".json")


def rows_at(folder):
    lines = (folder / "traces.jsonl").read_text(encoding="utf8").splitlines()
    rows = {r["id"]: r for r in map(json.loads, lines)}
    require(len(rows) == len(lines), f"{folder}: duplicate IDs")
    return rows


def launch(suite, route, audit, smoke):
    name = f"{suite}_{route}"
    tag = "smoke_" + name if smoke else name
    folder = OUT / tag
    answer = "none" if (suite, route) in PROBE else ("sample" if suite == "core" else "all")
    cmd = ["run.py", "--suite", suite, "--policy", "phase5/solution.py",
           "--config", f"phase5/configs/{route}.json", "--budget-profile", "standard",
           "--context-budget", "2000", "--planner-tokens", "48", "--answer-tokens", "120",
           "--answer", answer, "--device", "cuda", "--tag", tag, "--output", "runs/phase5/" + tag]
    if smoke:
        cmd.extend(["--limit", "3"])
    if not audit and not folder.exists():
        command = "python -u " + shlex.join(cmd)
        print(command, flush=True)
        with (OUT / "commands.log").open("a", encoding="utf8") as f:
            print(command, file=f)
        subprocess.run([sys.executable, "-u", *cmd], cwd=ROOT, check=True)
    else:
        print("Checking", tag, flush=True)
    require(all((folder / fn).is_file() for fn in ("summary.json", "traces.jsonl")),
            f"{folder}: missing files. Preserve and move any partial directory before resuming.")
    s = read(folder / "summary.json")
    m = s["metadata"]
    cfg = read(config(route))
    n = 3 if smoke else COUNTS[suite]
    scheduled = 0 if answer == "none" else (24 if answer == "sample" else n)
    require(m["config"] == cfg and m["policy_sha256"] == sha(POLICY) and m["suite"] == suite
            and m["answer"] == answer and m["device"] == "cuda" and m["budget_profile"] == "standard"
            and m["limits"] == vars(run.PROFILES["standard"]) and m["context_budget"] == 2000
            and m["planner_tokens"] == 48 and m["answer_tokens"] == 120 and m["answer_style"] == "short"
            and m["answer_count"] == scheduled and m["question_count"] == n
            and s["results"]["all"]["errors"] == 0, tag + ": stale run or errors")
    for file, digest in m["dataset"].items():
        require(sha(ROOT / "data" / file) == digest, tag + ": dataset changed")
    rows = rows_at(folder)
    require(len(rows) == n, tag + ": missing cases")
    return m, rows


class Replay:
    """CPU audit on recorded search hits, model replies and logits. Never used by solve()."""
    def __init__(self, suite, tok):
        corpora, qs, self.labels, _ = run.load_suite(ROOT / "data", suite)
        self.qs = {q["id"]: q for q in qs}
        self.lab = run.Lab(corpora, tok, policy, {}, None, "cuda", 2000, suite)
        self.suite = suite

    def close(self):
        self.lab.passage_cost.cache_clear()

    def verify(self, route, q, row, cfg, answer):
        case = self.qs[q]
        lab = self.lab
        docs = lab.docs[case["domain"]]
        question = case["question"]
        tag = f"{self.suite}/{route}/{q}"
        def check(ok, reason):
            require(ok, tag + ": " + reason)

        k1, k2 = (4, 12) if self.suite == "incidents" else (16, 16)
        q1 = question.splitlines()[0] if self.suite == "incidents" else question
        searches = row["searches"]
        first = searches[0]["hits"]
        check(row["error"] is None and row["selected"] and row["domain"] == case["domain"], "execution")
        check(searches[0]["query"] == lab.clip(q1, 360) and searches[0]["k"] == k1, "first request")
        check(all(len(set(s["hits"])) == len(s["hits"]) == s["k"] and set(s["hits"]) <= docs.keys()
                  for s in searches), "hit count")
        rr = iter(row["reranks"])
        def column(ids, query):
            obj = next(rr, None)
            check(obj is not None and obj["ids"] == ids and obj["query"] == lab.clip(query, 360),
                  "rerank input")
            return dict(zip(ids, obj["scores"], strict=True))

        primary = column(first, question)
        sizes = {pid: lab.passage_cost(case["domain"], pid) for pid in first}
        ids = [] if route == "A" else policy.reading_order(
            policy.sort_scores(first, primary), sizes, 1200, cfg["read_cap"])
        check(row["reads"] == ([] if route == "A" else [ids]) and
              row["read_tokens"] == sum(sizes[i] for i in ids) <= 1200, "reading budget")
        expected_answer = answer == "all" or (answer == "sample" and case["sample_answer"])
        check([c["phase"] for c in row["calls"]] == ["rewrite"] + ["answer"] * int(expected_answer)
              and (row["prediction"] is not None) == expected_answer, "answer schedule")
        call = row["calls"][0]
        check(call["evidence_ids"] == ids and call["output_tokens"] <= 48, "planner evidence")
        parsed = policy.parse_plan(call["text"], question, [docs[i] for i in ids])
        decision, symbol, backup, status = parsed
        action, q2 = policy.decide(parsed, q1, k1, k2, cfg)
        go = action == "continue"
        check(len(searches) == row["search_count"] == 1 + go and
              row["candidate_calls"] == k1 + k2 * go <= 32, "search budget")
        new, local = [], {}
        if go:
            check(searches[1]["k"] == k2 and searches[1]["query"] == lab.clip(q2, 360), "second query")
            new = [i for i in searches[1]["hits"] if i not in primary]
            if new:
                primary.update(column(new, question))
        pool = first + new
        if cfg["guide"] and symbol:
            local = column(pool, backup)
        check(next(rr, None) is None and row["rerank_pairs"] == len(pool) + len(local) <= 64, "rerank budget")
        label = self.labels[q]
        def hits(keys):
            return run.matched_evidence(label, docs, keys)
        first_hits, pool_hits = hits(first), hits(pool)
        check(row["round_evidence_hits"] == [first_hits] + [pool_hits] * go and
              row["first_read_evidence_hits"] == hits(ids) and row["pool_coverage"] == mean(pool_hits)
              and row["pool_complete"] == all(pool_hits), "pool metrics")
        # Same count_context and same greedy selection as the live run, including source numbering.
        lab.config = cfg
        tools = run.Tools(lab, case["domain"])
        tools.seen.update(pool)
        replay = []
        for mode in (["original", "sum", "rrf5", "rrf60"] if cfg["guide"] else ["original"]):
            order = policy.fuse(pool, primary, local, mode)
            if not local and mode != "original":
                replay.append(dict(replay[0], mode=mode))
                continue
            chosen = policy.select(question, order, tools.public, cfg)
            h = hits(chosen)
            used = tools.count_context(chosen)
            if mode == "original":
                check(row["selections"] == [dict(input=order, output=chosen)] and row["selected"] == chosen
                      and row["context_tokens"] == used <= 2000 and row["selected_evidence_hits"] == h
                      and row["coverage"] == mean(h) and row["complete"] == all(h), "selection replay")
            if cfg["guide"]:
                replay.append(dict(suite=self.suite, id=q, mode=mode, active=int(bool(local)),
                                   coverage=mean(h), complete=int(all(h)), tokens=used,
                                   kept=points(h), selected=json.dumps(chosen)))
        detail = dict(suite=self.suite, route=route, id=q, kind=row["kind"], decision=decision,
                      action=action, parse=status, fallback=int(status in ("format","empty_or_template")),
                      planner_limit=int(call["finish_reason"] == "length"), symbol=symbol, backup=backup,
                      actual_query=searches[1]["query"] if go else "", unique_new=len(new),
                      first=points(first_hits), read=points(hits(ids)), pool=points(pool_hits),
                      kept=points(row["selected_evidence_hits"]), first_full=int(all(first_hits)),
                      pool_coverage=row["pool_coverage"], coverage=row["coverage"],
                      complete=int(row["complete"]), requests=row["candidate_calls"],
                      pairs=row["rerank_pairs"], read_tokens=row["read_tokens"], raw=call["text"])
        return detail, replay


def points(hits):
    return " ".join(str(i) for i, v in enumerate(hits, 1) if v)


def summarize(suite, route, rows, plans):
    stats = dict(suite=suite, route=route, n=len(rows))
    for field in ("pool_coverage", "pool_complete", "coverage", "complete", "search_count",
                  "candidate_calls", "read_tokens", "rerank_pairs", "context_tokens",
                  "llm_input_tokens", "llm_output_tokens", "citation_coverage", "answer_format_valid"):
        vals = [r[field] for r in rows.values() if field in r]
        stats[field] = mean(vals) if vals else ""
    stats["answers"] = sum(r["prediction"] is not None for r in rows.values())
    stats["model_stop"] = sum(d["action"] == "model" for d in plans.values())
    stats["repeat_stop"] = sum(d["action"] == "repeat" for d in plans.values())
    stats["fallback"] = sum(d["fallback"] for d in plans.values())
    stats["planner_limit"] = sum(d["planner_limit"] for d in plans.values())
    stats["endpoints"] = sum(bool(d["symbol"]) for d in plans.values())
    return stats


def compare(suite, ref, test, left, right, plans):
    require(left.keys() == right.keys(), suite + ": question sets differ")
    for q, a in left.items():
        b = right[q]
        old, new = a["selected_evidence_hits"], b["selected_evidence_hits"]
        old_pool, new_pool = a["round_evidence_hits"][-1], b["round_evidence_hits"][-1]
        def gained(x, y):
            return points([j and not i for i,j in zip(x, y, strict=True)])
        yield dict(suite=suite, comparison=ref + "->" + test, id=q, kind=b["kind"],
                   action=plans[q]["action"], old_coverage=a["coverage"], new_coverage=b["coverage"],
                   old_complete=int(a["complete"]), new_complete=int(b["complete"]),
                   pool_gain=gained(old_pool,new_pool), pool_loss=gained(new_pool,old_pool),
                   kept_gain=gained(old,new), kept_loss=gained(new,old),
                   delta=b["coverage"]-a["coverage"], delta_pool=b["pool_coverage"]-a["pool_coverage"],
                   search_saved=a["search_count"]-b["search_count"],
                   requests_saved=a["candidate_calls"]-b["candidate_calls"])


def controls(suite, route, ref, rows):
    for q, b in rows.items():
        a = ref[q]
        tag = f"{suite}/{route}/{q}"
        require(a["searches"][0] == b["searches"][0] and a["reranks"][0] == b["reranks"][0],
                tag + ": first round drift")
        if route in ("C", "bare", "focus"):
            require(a["reads"] == b["reads"] and
                    all(a["calls"][0][k] == b["calls"][0][k] for k in ("text","evidence_ids","finish_reason")),
                    tag + ": planner drift")
            if b["search_count"] == 2 and (route == "C" or a["searches"][1]["query"] == b["searches"][1]["query"]):
                require(a["searches"] == b["searches"] and a["selected"] == b["selected"],
                        tag + ": identical query changed retrieval/selection")


def baseline(suite, meta):
    path = ROOT / "runs" / ("phase3/rank_2000" if suite == "core" else "phase4/investigation_32")
    if not all((path / f).is_file() for f in ("summary.json", "traces.jsonl")):
        print("No prior Top32 at", path, "- skipping only the historical comparison.")
        return None
    s = read(path / "summary.json")
    m = s["metadata"]
    cfg = m["config"]
    require(all(m[k] == meta[k] for k in ("suite","dataset","models","context_budget","device","limits"))
            and cfg["retriever"] == "rrf" and cfg["top_k"] == 32 and cfg["rerank"]
            and cfg["selection"] == "rank" and cfg["bm25_weight"] == 1 and cfg["rrf_c"] == 60
            and s["results"]["all"]["errors"] == 0, f"{path}: incompatible baseline")
    rows = rows_at(path)
    require(all(not r["error"] and r["search_count"] == 1 and r["candidate_calls"] == 32
                and r["rerank_pairs"] == 32 for r in rows.values()), "incomplete Top32")
    return rows


def process(jobs, audit=False, smoke=False):
    from transformers import AutoTokenizer
    from models import READER
    tok = AutoTokenizer.from_pretrained(READER[0], revision=READER[1], local_files_only=True)
    require(len(tok.encode(policy.PLAN, add_special_tokens=False)) <= 180, "planner prompt clipped")
    results, old = {}, {}
    summary, comparisons, details, replay, bridge, stops, ranks = [], [], [], [], [], [], []
    pinned = None
    for suite, route in jobs:
        cfg = read(config(route))
        require(cfg == dict(retriever="rrf",k1=1.2,b=0.75,rrf_c=60,bm25_weight=1.0,
                            selection="rank",route="B" if route in ("bare","focus") else route,
                            read_cap=5,endpoint=route in ("bare","focus"),guide=route=="focus",fusion="original"), "config drift")
        m, rows = launch(suite, route, audit, smoke)
        if pinned is None:
            pinned = m["models"]
        require(m["models"] == pinned, "model revisions changed")
        audit_lab = Replay(suite, tok)
        require(set(rows) == set(list(audit_lab.qs)[:len(rows)]), suite + ": wrong question set")
        ds = {}
        for q, r in rows.items():
            d, variants = audit_lab.verify(route, q, r, cfg, m["answer"])
            ds[q] = d
            replay.extend(variants)
            if smoke:
                print(q, "=>", d["parse"], d["raw"], flush=True)
            if r["kind"] == "dependent" and r["round_evidence_hits"][0] == [True, False]:
                bridge.append(dict(route=route, id=q, first_clue_read=int(r["first_read_evidence_hits"][0]),
                                   second_recalled=int(r["round_evidence_hits"][-1][1]),
                                   second_kept=int(r["selected_evidence_hits"][1]),
                                   action=d["action"], query=d["actual_query"]))
            if route == "focus":
                order = r["selections"][0]["input"]
                local = []
                if d["symbol"]:
                    rr = r["reranks"][-1]
                    local = policy.sort_scores(rr["ids"],dict(zip(rr["ids"],rr["scores"])))
                for i,g in enumerate(audit_lab.labels[q]["evidence"],1):
                    def best(seq):
                        return min((j for j,k in enumerate(seq,1) if k in g["supports"]),default="")
                    ranks.append(dict(suite=suite,id=q,point=i,symbol=d["symbol"],
                                      first=int(r["round_evidence_hits"][0][i-1]),
                                      found=int(r["round_evidence_hits"][-1][i-1]),
                                      original_rank=best(order), local_rank=best(local),
                                      kept=int(r["selected_evidence_hits"][i-1])))
        audit_lab.close()
        del audit_lab
        stats = summarize(suite, route, rows, ds)
        print(f"{suite}/{route} OK | n={len(rows)} pool={stats['pool_coverage']:.2%} "
              f"coverage={stats['coverage']:.2%} complete={stats['complete']:.2%} "
              f"fallback={stats['fallback']} stops={stats['model_stop']+stats['repeat_stop']}",flush=True)
        if smoke:
            table("smoke", list(ds.values()))
            require(stats["fallback"] < len(rows), "All smoke plans invalid. Inspect smoke.csv before continuing.")
            continue
        results[suite, route] = rows
        if route == "B" and (suite, "A") in results:
            controls(suite, route, results[suite,"A"], rows)
            comparisons.extend(compare(suite,"A","B",results[suite,"A"],rows,ds))
        if route in ("C","bare","focus"):
            ref = results[suite,"B"]
            controls(suite, route, ref, rows)
            comparisons.extend(compare(suite,"B",route,ref,rows,ds))
            if route == "focus":
                comparisons.extend(compare(suite,"bare",route,results[suite,"bare"],rows,ds))
            if route == "C":
                for q, r in rows.items():
                    b = ref[q]
                    full = all(r["round_evidence_hits"][0])
                    stop = r["search_count"] == 1
                    stops.append(dict(suite=suite,id=q,action=ds[q]["action"],first_full=int(full),
                                      extra_when_full=int(full and not stop),
                                      lost_new_evidence=int(stop and b["pool_coverage"] > r["pool_coverage"]),
                                      lost_coverage=int(stop and b["coverage"] > r["coverage"]),
                                      delta_C_B=r["coverage"]-b["coverage"],
                                      saved=b["candidate_calls"]-r["candidate_calls"]))
        if suite != "incidents":
            if suite not in old:
                old[suite] = baseline(suite, m)
            if old[suite] is not None:
                comparisons.extend(compare(suite,"single32",route,old[suite],rows,ds))
        details.extend(ds.values())
        summary.append(stats)
        # Leave useful progress even when later runs are interrupted.
        prefix = "formal_" if jobs == FORMAL else ("probe_" if jobs == [("core","B")] + PROBE else "")
        for name, part in (("summary",summary),("plans",details),("pairs",comparisons),
                           ("bridge",bridge),("stops",stops),("fusion_cases",replay),("evidence",ranks)):
            table(prefix+name, part)
        if replay:
            agg = []
            for group in ("investigation","core"):
                for mode in ("original","sum","rrf5","rrf60"):
                    xs = [x for x in replay if x["suite"]==group and x["mode"]==mode]
                    if xs:
                        agg.append(dict(suite=group,mode=mode,n=len(xs),active=sum(x["active"] for x in xs),
                                        coverage=mean(x["coverage"] for x in xs),
                                        complete=mean(x["complete"] for x in xs)))
            table(prefix+"fusion",agg)
    if not smoke:
        print("Verified all scheduled comparisons.", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["smoke","formal","probe","all","audit"])
    action = ap.parse_args().action
    OUT.mkdir(parents=True, exist_ok=True)
    if action == "smoke":
        process([("incidents","B")], smoke=True)
    else:
        jobs = FORMAL if action=="formal" else PROBE if action=="probe" else FORMAL+PROBE
        if action=="probe":
            # Reuse the formal B condition; launch it once if running probes first.
            jobs = [("core","B")] + jobs
        process(jobs, audit=action=="audit")
    print("DONE", action, "->", OUT, flush=True)


if __name__ == "__main__":
    main()

"""Run and validate PJ2 Phase 4. Launch from the PJ2 directory."""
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
OUT = ROOT / "runs/phase4"
BASE = ROOT / "runs/core/rrf"
POLICY = HERE / "solution.py"
SIZES = (160, 96)
METHODS = ("fixed", "overlap", "structure", "shuffle")
os.environ.update(HF_HUB_OFFLINE="1", PYTHONHASHSEED="0", OMP_NUM_THREADS="2",
                  OPENBLAS_NUM_THREADS="1")
sys.path.insert(0, str(ROOT))
import run
from chunk_lab import evidence_hits, intact


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output_table(name, fields, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)


def config(name):
    return HERE / "configs" / (name + ".json")


def run_one(name, suite, answer, budget, n, expected, *, audit=False, smoke=False):
    cfg = read(config(name))
    k = cfg["top_k"]
    profile = "extended" if k == 64 else "standard"
    reuse = name == "k32"
    folder = BASE if reuse else OUT / name
    cmd = ["run.py", "--suite", suite, "--policy", "phase4/solution.py",
           "--config", f"phase4/configs/{name}.json", "--answer", answer,
           "--budget-profile", profile, "--context-budget", str(budget),
           "--device", "cuda", "--tag", "phase4-smoke" if smoke else name]
    if smoke:
        cmd += ["--limit", "2"]
    else:
        cmd += ["--output", f"runs/phase4/{name}"]
    if not reuse and not audit and (smoke or not folder.exists()):
        command = "python -u " + shlex.join(cmd)
        print(command, flush=True)
        with (OUT / "commands.log").open("a", encoding="utf-8") as f:
            print(command, file=f)
        subprocess.run([sys.executable, "-u", *cmd], cwd=ROOT, check=True)
        if smoke:
            return
    else:
        print("Checking", folder, flush=True)
    check((folder / "summary.json").is_file() and (folder / "traces.jsonl").is_file(),
          f"{folder}: expected complete output; preserve and move partial runs before retrying")
    s = read(folder / "summary.json")
    m, a = s["metadata"], s["results"]["all"]
    check(m["suite"] == suite and m["config"] == cfg and m["device"] == "cuda"
          and m["context_budget"] == budget and m["answer"] == answer
          and m["answer_tokens"] == 120 and m["answer_style"] == "short"
          and m["budget_profile"] == profile and m["question_count"] == n == a["n"]
          and m["answer_count"] == (n if answer == "all" else 0)
          and a["errors"] == 0, name + ": unexpected metadata or errors")
    if reuse:
        old = ROOT / "phase2/solution.py"
        if old.is_file():
            check(m["policy_sha256"] == sha(old), "Phase 2 RRF policy mismatch")
    else:
        check(m["policy_sha256"] == sha(POLICY), name + ": policy changed")
    for file, digest in m["dataset"].items():
        check(sha(ROOT / "data" / file) == digest, name + ": dataset changed")
    traces = [json.loads(line) for line in (folder / "traces.jsonl").read_text(encoding="utf8").splitlines()]
    rows = {r["id"]:r for r in traces}
    check(len(rows) == len(traces) == n and set(rows) == expected, name + ": ID mismatch")
    for q, r in rows.items():
        tag = name + " " + q
        check(r["error"] is None and r["search_count"] == len(r["searches"]) == 1
              and len(r["selections"]) == 1 and not r["reads"] and
              r["candidate_calls"] == r["searches"][0]["k"] == k
              and (r["prediction"] is not None) == (answer == "all")
              and 0 < r["context_tokens"] <= budget and r["selected"], tag)
        ids = r["searches"][0]["hits"]
        check(len(set(ids)) == len(ids) == k, tag + ": duplicate or missing hits")
        order = ids
        if cfg.get("rerank"):
            check(len(r["reranks"]) == 1 and r["rerank_pairs"] == k, tag)
            rr = r["reranks"][0]
            check(rr["ids"] == ids and len(rr["scores"]) == k, tag)
            order = sorted(ids, key=dict(zip(ids,rr["scores"])).get, reverse=True)
        else:
            check(not r["reranks"] and not r["rerank_pairs"], tag)
        check(r["selections"][0] == {"input":order, "output":r["selected"]}
              and [pid for pid in order if pid in r["selected"]] == r["selected"], tag)
    print(f'{name} OK | n={n} | pool={a["pool_coverage"]["mean"]:.2%} | '
          f'in={a["coverage"]["mean"]:.2%} | complete={a["complete"]["mean"]:.2%}', flush=True)
    return s, rows


def query_check(bundle):
    first, initial = next(iter(bundle.values()))
    for s, rows in bundle.values():
        check(s["metadata"]["models"] == first["metadata"]["models"], "Model revisions changed")
        check(all(r["searches"][0]["query"] == initial[q]["searches"][0]["query"]
                  for q,r in rows.items()), "Query mismatch between conditions")


def diagnostics(audit):
    _, qs, labels, _ = run.load_suite(ROOT / "data", "investigation")
    s, rows = run_one("investigation_32", "investigation", "none", 2000, 24,
                      {q["id"] for q in qs}, audit=audit)
    metrics = ("pool_coverage","coverage","complete","context_tokens")
    groups = ["all","sources/1","sources/2","sources/3"]
    output_table("investigation.csv", ["group","n",*metrics],
                 ([g,s["results"][g]["n"],*[s["results"][g][f]["mean"] for f in metrics]] for g in groups))
    losses = []
    for q,r in rows.items():
        for i, (g, found, kept) in enumerate(zip(labels[q]["evidence"],r["round_evidence_hits"][0],
                                                 r["selected_evidence_hits"],strict=True),1):
            order = r["selections"][0]["input"]
            rank = min((order.index(x)+1 for x in g["supports"] if x in order),default="")
            losses.append([q,r["reference_sources"],i,rank,"kept" if kept else "selection" if found else "retrieval"])
    output_table("investigation_points.csv",["id","sources","point","best_rank","stage"],losses)


def scan(audit):
    _, questions, _, _ = run.load_suite(ROOT / "data", "core")
    ids = {q["id"] for q in questions}
    bundle = {}
    for k in [32,8,16,64]:
        bundle[k] = run_one(f"k{k}", "core", "all" if k==32 else "none", 2000, 80, ids, audit=audit)
    query_check(bundle)
    metrics = ["candidate_calls","pool_coverage","pool_complete","coverage","complete","context_tokens"]
    output_table("scan.csv", ["k","n",*metrics],
        ([k,80,*[bundle[k][0]["results"]["all"][f]["mean"] for f in metrics]] for k in sorted(bundle)))
    output_table("scan_questions.csv", ["k","id",*metrics],
        ([k,q,*[r[f] for f in metrics]] for k in sorted(bundle) for q,r in bundle[k][1].items()))
    diffs = []
    for k in (8,16,64):
        for q,r in bundle[k][1].items():
            b = bundle[32][1][q]
            for i,(old,new,left,right) in enumerate(zip(b["round_evidence_hits"][0],r["round_evidence_hits"][0],
                    b["selected_evidence_hits"],r["selected_evidence_hits"],strict=True),1):
                if (old,left)!=(new,right):
                    diffs.append([k,q,i,int(old),int(new),int(left),int(right)])
    output_table("scan_changes.csv", ["k","id","point","pool32","pool_k","selected32","selected_k"],diffs)


def boundaries(docs, tokenizer):
    policy = run.load_policy(POLICY)
    checks, spans = [], {}
    for doc in docs:
        text = doc["text"]
        offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                            verbose=False)["offset_mapping"]
        starts = tuple(a for a,b in offsets)
        for size in SIZES:
            lengths = {}
            for method in METHODS:
                name = f"{method}_{size}"
                cfg = read(config(name))
                check(cfg["splitter"] == method and cfg["chunk_size"] == size
                      and cfg["top_k"] == 16 and cfg["seed"] == 20261225, name)
                tokens = policy._token_windows(doc, starts, cfg)
                lengths[method] = [b-a for a,b in tokens]
                chars = policy.split(doc, starts, cfg)
                check(len(chars)==len(tokens) and tokens[0][0]==0 and tokens[-1][1]==len(starts),
                      name + ": token mapping changed")
                end = 0
                for i,(a,b) in enumerate(chars):
                    check(0 <= a <= end < b <= len(text), name + ": invalid span")
                    if method != "overlap":
                        check(a == end, name + ": unexpected overlap")
                    if i:
                        check(tokens[i-1][1]-tokens[i][0] == (size//4 if method=="overlap" else 0), name)
                    end = b
                check(end == len(text), name)
                spans[(name,doc["id"])] = chars
            x,y = lengths["structure"],lengths["shuffle"]
            check(sorted(x)==sorted(y), "Unmatched token lengths for " + doc["id"])
            checks.append([size,doc["id"],len(starts),len(x),int(x!=y),json.dumps(x),json.dumps(y)])
    output_table("length_check.csv",["size","source","source_tokens","chunks","changed","structure","shuffle"],checks)
    print(f"Length and boundary checks passed: {len(checks)} document/size pairs, "
          f"{sum(x[4] for x in checks)} changed.",flush=True)
    return spans


def detail(name, sizes, labels, rows):
    def parse(pid):
        source, coords = pid.rsplit("#", 1)
        a,b = map(int,coords.split(":"))
        check((a,b) in sizes[name,source], f"{name} unexpected chunk {pid}")
        return {"source":source,"start":a,"end":b}
    for q,r in rows.items():
        evidence = labels[q]["evidence"]
        pool = [parse(pid) for pid in r["searches"][0]["hits"]]
        chosen = [parse(pid) for pid in r["selected"]]
        cites = [parse(pid) for pid in r["prediction"]["citations"] if pid in r["selected"]]
        found, kept = evidence_hits(evidence,pool), evidence_hits(evidence,chosen)
        whole = intact(evidence,chosen)
        cited = evidence_hits(evidence,cites) if r["prediction"]["answer"].strip() else [False]*len(evidence)
        check(found==r["round_evidence_hits"][0] and kept==r["selected_evidence_hits"],name+" "+q)
        check(abs(sum(whole)/len(whole)-r["intact_coverage"])<1e-8 and
              abs(sum(cited)/len(cited)-r["citation_coverage"])<1e-8, name+" "+q)
        for i,group in enumerate(evidence):
            for span in group:
                source,a,b = (span[k] for k in ("source","start","end"))
                overlap = [f"{x}:{y}" for x,y in sizes[name,source] if x < b and y > a]
                in_window = [f"{x['start']}:{x['end']}" for x in chosen
                             if x["source"]==source and x["start"]<b and x["end"]>a]
                yield [name,q,i+1,source,a,b," ".join(overlap)," ".join(in_window),
                       *map(int,[found[i],kept[i],whole[i],cited[i]])]


def chunking(audit, smoke=False):
    from transformers import AutoTokenizer
    from models import READER
    tok = AutoTokenizer.from_pretrained(READER[0],revision=READER[1],local_files_only=True)
    docs, qs, labels, _ = run.load_suite(ROOT / "data", "chunking")
    spans = boundaries(docs,tok)
    ids = {q["id"] for q in qs}
    if smoke:
        run_one("structure_96","chunking","all",650,2,ids,smoke=True)
        return
    bundle, cases, summary = {}, [], []
    metrics = ["pool_coverage","coverage","complete","intact_coverage","citation_coverage",
               "answer_format_valid","answer_hit_limit","context_tokens"]
    index_fields = ["passages","source_tokens","indexed_tokens","indexed_to_source_tokens"]
    for size in SIZES:
        for method in METHODS:
            name = f"{method}_{size}"
            s,rows = run_one(name,"chunking","all",650,20,ids,audit=audit)
            bundle[name] = (s,rows)
            idx = s["metadata"]["index"]
            check(idx["documents"] == len(docs) == 43 and idx["passages"] ==
                  sum(len(spans[name,doc["id"]]) for doc in docs),name)
            summary.append([size,method,len(rows),*[idx[k] for k in index_fields],
                            *[s["results"]["all"][k]["mean"] for k in metrics]])
            cases.extend(detail(name,spans,labels,rows))
    query_check(bundle)
    output_table("chunking.csv",["size","method","n",*index_fields,*metrics],summary)
    output_table("boundaries.csv",["run","id","point","source","start","end","index_spans","selected_spans",
                                  "point_found","point_kept","point_intact","point_cited"],cases)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["all","investigation","scan","chunk","smoke","audit"],default="all",nargs="?")
    action = ap.parse_args().action
    OUT.mkdir(parents=True,exist_ok=True)
    audit = action=="audit"
    if action in ("all","investigation","audit"):
        diagnostics(audit)
    if action in ("all","scan","audit"):
        scan(audit)
    if action in ("all","chunk","audit","smoke"):
        chunking(audit,action=="smoke")
    print("DONE",action,"->",OUT)


if __name__ == "__main__":
    main()

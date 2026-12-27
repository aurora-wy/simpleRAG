"""Phase 7A. Standard budget, one policy, no answer generation."""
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
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "runs/phase7a"
POLICY = HERE / "solution.py"
os.environ.update(HF_HUB_OFFLINE="1", PYTHONHASHSEED="0", OMP_NUM_THREADS="2",
                  OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
sys.path.insert(0, str(ROOT))
import run
from playback import Playback, check

policy = run.load_policy(POLICY)
SUITES = {"core": 80, "investigation": 24}
ROUTES = dict(single=[32], balanced=[16,16], front=[24,8], deep=[16,8,8], plain=[16,8,8])
LIMITS = run.PROFILES["standard"]


def config(name):
    cfg = json.loads((HERE/"configs"/(name+".json")).read_bytes())
    check(cfg == dict(retriever="rrf", k1=1.2, b=0.75, bm25_weight=1, rrf_c=60,
                      selection="rank", rounds=ROUTES[name], read_cap=6, guide=name!="plain",
                      allow_stop=False), "Unexpected config " + name)
    return cfg


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(folder, name, rows):
    with (folder/(name+".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def points(h):
    return " ".join(str(i) for i, v in enumerate(h, 1) if v)


def difference(a, b):
    return points([y and not x for x,y in zip(a, b, strict=True)])


def audit_row(lab, item, label, row, name):
    """Replay the policy and verify the official score before attributing any losses."""
    q = item["id"]
    tag = lab.suite + "/" + name + "/" + q
    check(row["id"] == q and row["domain"] == item["domain"] and row["kind"] == label["kind"]
          and row["error"] is None and row["prediction"] is None, tag+" invalid row")
    plans = []
    sim = Playback(lab, row)
    chosen = policy._multi(item["question"], sim.public, lab.config, plans)
    check(chosen and chosen == row["selected"] and sim.selections == row["selections"]
          and sim.reranks == row["reranks"] and sim.reads == row["reads"]
          and sim.searches == row["searches"] and sim.calls == row["calls"]
          and [s["k"] for s in sim.searches] == ROUTES[name]
          and len(plans) == len(sim.calls) == len(sim.searches)-1 <= 2
          and len(sim.searches) == row["search_count"]
          and sim.count_context(chosen) == row["context_tokens"] <= 2000
          and sim.read_tokens == row["read_tokens"] <= 1200
          and sim.candidates == row["candidate_calls"] == 32
          and sim.rerank_pairs == row["rerank_pairs"] == len(sim.seen) <= 32,
          tag+" replay mismatch")
    def hits(ids):
        return run.matched_evidence(label, sim.docs, ids)
    pool, rounds = set(), []
    for s in sim.searches:
        pool.update(s["hits"])
        rounds.append(hits(pool))
    kept = hits(chosen)
    check(rounds == row["round_evidence_hits"] and kept == row["selected_evidence_hits"]
          and mean(kept) == row["coverage"] and all(kept) == row["complete"]
          and mean(rounds[-1]) == row["pool_coverage"] and all(rounds[-1]) == row["pool_complete"]
          and hits(sim.reads[0] if sim.reads else []) == row["first_read_evidence_hits"],
          tag+" evidence mismatch")
    base = dict(suite=lab.suite, route=name, id=q, question_kind=row["kind"], domain=row["domain"])
    decisions = []
    for step, call in zip(plans, sim.calls, strict=True):
        i = step["after"]
        search = sim.searches[i]
        decisions.append(dict(**base, **step, actual_query=search["query"],
                              repeat=any((search["query"],search["k"]) == (s["query"],s["k"])
                                         for s in sim.searches[:i]),
                              input_tokens=call["input_tokens"], output_tokens=call["output_tokens"],
                              limit=call["finish_reason"] == "length",
                              read_hits=points(hits(call["evidence_ids"])),
                              new_hits=difference(rounds[i-1],rounds[i])))
    rank = {pid:i for i,pid in enumerate(sim.selections[0]["input"],1)}
    details = []
    for j,g in enumerate(label["evidence"]):
        ids = set(g["supports"])
        best = min(ids & pool, key=rank.get, default=None)
        details.append(dict(**base, point=j+1,
                            state="kept" if kept[j] else ("dropped" if best else "missed"),
                            first_found=next((i for i,h in enumerate(rounds,1) if h[j]),""),
                            best_rank=rank.get(best,""), best_id=best or "",
                            best_tokens=lab.passage_cost(row["domain"],best) if best else "",
                            window_left=2000-row["context_tokens"]))
    # Offline prefix comparison, using the same scores, order, tokenizer and greedy selector.
    before = kept
    if len(rounds) == 3:
        pre = set(sim.searches[0]["hits"] + sim.searches[1]["hits"])
        order = [pid for pid in rank if pid in pre]
        before = hits(policy.select(item["question"], order, sim.public, lab.config))
    case = dict(**base, pool=row["pool_coverage"], coverage=row["coverage"],
                complete=row["complete"], first=points(rounds[0]), final_pool=points(rounds[-1]),
                kept=points(kept), lost_in_selection=difference(kept,rounds[-1]),
                third_gain=difference(before, kept), third_loss=difference(kept, before),
                delta_third=mean(kept)-mean(before), read=row["read_tokens"],
                pairs=row["rerank_pairs"], context=row["context_tokens"],
                empty_read=bool(sim.reads and not sim.reads[0]),
                guide=any(d["kind"] == "guide" for d in decisions),
                repeat=any(d["repeat"] for d in decisions),
                fallback=sum(d["status"]=="fallback" for d in decisions),
                clipped=sum(d["limit"] for d in decisions))
    return case, decisions, details


def collect(lab, items, labels, paths, name, audit=False, smoke=False):
    suite = lab.suite
    tag = ("smoke_" if smoke else "") + suite + "_" + name
    lab.config = config(name)
    folder = OUT / tag
    pending = not folder.exists()
    if pending:
        check(not audit, "Missing "+tag)
        # Interrupted or OOM jobs remain outside the completed run tree.
        work = ROOT/"runs"/"phase7a_pending"
        work.mkdir(exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=tag+"_", dir=work))
        args = ["run.py","--suite",suite,"--policy","phase7a/solution.py",
                "--config","phase7a/configs/"+name+".json","--answer","none",
                "--budget-profile","standard","--context-budget","2000","--planner-tokens","48",
                "--answer-tokens","120","--device","cuda","--tag","phase7a-"+tag,
                "--output",stage.relative_to(ROOT).as_posix()]
        if smoke:
            args.extend(["--limit",str(len(items))])
        cmd = "python -B -u " + shlex.join(args)
        print(cmd, flush=True)
        with (OUT/"commands.log").open("a", encoding="utf8") as f:
            print(cmd,file=f)
        subprocess.run([sys.executable,"-B","-u",*args], cwd=ROOT, check=True)
    else:
        stage = folder
        print("Checking existing",tag,flush=True)
    summary = json.loads((stage/"summary.json").read_bytes())
    m = summary["metadata"]
    expected = dict(policy_sha256=digest(POLICY), config=lab.config, suite=suite, device="cuda",
                    budget_profile="standard", limits=vars(LIMITS), context_budget=2000,
                    answer_style="short", answer="none", answer_count=0, planner_tokens=48,
                    answer_tokens=120, question_count=len(items), dataset={p.name:digest(p) for p in paths})
    for k,v in expected.items():
        check(m[k]==v, f"{tag}: incompatible {k} in {stage}")
    rows = [json.loads(line) for line in (stage/"traces.jsonl").read_text(encoding="utf8").splitlines()]
    check(len(rows)==len(items) and summary["results"]["all"]["errors"]==0
          and run.summarize(rows)==summary["results"], tag+" incomplete or stale summary")
    results = [audit_row(lab,item,labels[item["id"]],row,name)
               for item,row in zip(items,rows,strict=True)]
    if smoke:
        check(any(d["status"]!="fallback" for _,ds,_ in results for d in ds), tag+" all plans failed")
    if pending:
        stage.rename(folder)
    print(f"{tag} OK | n={len(rows)} | pool={mean(r['pool_coverage'] for r in rows):.2%} | "
          f"in={mean(r['coverage'] for r in rows):.2%} | full={sum(r['complete'] for r in rows)}",flush=True)
    return rows, results, m


def report(folder, all_rows, audits):
    cases = [c for c,_,_ in audits]
    plans = [p for _,ps,_ in audits for p in ps]
    evidence = [e for _,_,es in audits for e in es]
    summary, pairs, scores = [], [], {}
    for suite, groups in all_rows.items():
        for rowset in zip(*groups.values(), strict=True):
            by = dict(zip(groups, rowset, strict=True))
            q = by["deep"]["id"]
            check(all(r["id"]==q for r in rowset), "unaligned questions")
            for name in ("plain","balanced"):
                x,y = by[name],by["deep"]
                check(x["searches"][0]==y["searches"][0] and x["reads"][0]==y["reads"][0]
                      and x["calls"][0]["text"]==y["calls"][0]["text"],q+" first planning mismatch")
            check(by["balanced"]["searches"][1]["query"]==by["deep"]["searches"][1]["query"],
                  q+" second query mismatch")
            comparisons = [("single",b) for b in ("balanced","front","deep")]
            comparisons += [("balanced","front"),("balanced","deep"),("front","deep"),("plain","deep")]
            for a,b in comparisons:
                x,y = by[a],by[b]
                u,v = x["round_evidence_hits"][-1],y["round_evidence_hits"][-1]
                h,k = x["selected_evidence_hits"],y["selected_evidence_hits"]
                pairs.append(dict(suite=suite,id=q,kind=x["kind"],pair=a+"->"+b,
                                  pool_gain=difference(u,v),pool_loss=difference(v,u),
                                  kept_gain=difference(h,k),kept_loss=difference(k,h),
                                  delta_pool=mean(v)-mean(u),delta_coverage=mean(k)-mean(h),
                                  delta_full=int(all(k))-int(all(h))))
        for name,rows in groups.items():
            cs = [c for c in cases if (c["suite"],c["route"])==(suite,name)]
            check([c["id"] for c in cs]==[r["id"] for r in rows], "case order")
            cohorts = {"all":cs}
            for c,r in zip(cs,rows,strict=True):
                key = "sources/"+str(r["reference_sources"]) if suite=="investigation" else r["kind"]
                cohorts.setdefault(key,[]).append(c)
                if suite=="core":
                    cohorts.setdefault("domain/"+r["domain"],[]).append(c)
                    if key!="freshstack":
                        cohorts.setdefault("docs",[]).append(c)
            for key,sub in cohorts.items():
                avg = {k:mean(c[k] for c in sub) for k in ("pool","coverage","pairs","read","context","delta_third")}
                counts = {k:sum(c[k] for c in sub) for k in
                          ("complete","guide","repeat","fallback","clipped","empty_read")}
                summary.append(dict(suite=suite,route=name,group=key,n=len(sub),**avg,**counts,
                                    retrieval_gap=1-avg["pool"],selection_gap=avg["pool"]-avg["coverage"]))
            scores[suite,name] = mean(c["coverage"] for c in cs)
    overview = []
    for name in ROUTES:
        x,y = scores["core",name],scores["investigation",name]
        overview.append(dict(route=name,core=x,investigation=y,public_mean=(x+y)/2))
        print(f"{name:10} Core {x:.2%}  Investigation {y:.2%}  public mean {(x+y)/2:.2%}")
    for name,rows in dict(overview=overview,summary=summary,cases=cases,plans=plans,
                          evidence=evidence,pairs=pairs).items():
        table(folder,name,rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["smoke","all","audit"])
    action = parser.parse_args().action
    OUT.mkdir(exist_ok=True,parents=True)
    from transformers import AutoTokenizer
    from models import READER
    tok = AutoTokenizer.from_pretrained(READER[0],revision=READER[1],local_files_only=True)
    pins, results, audits = None, {}, []
    smoke = action=="smoke"
    for suite,size in SUITES.items():
        source, items, labels, paths = run.load_suite(ROOT/"data",suite)
        check(len(items)==size, suite+" size")
        lab = run.Lab(source,tok,policy,{},None,"cpu",2000,suite,LIMITS,48,120)
        results[suite] = {}
        for name in (["deep"] if smoke else ROUTES):
            rows, detail, meta = collect(lab,items[:3] if smoke else items,labels,paths,
                                         name,action=="audit",smoke)
            if pins is None:
                pins = meta["models"]
            check(pins==meta["models"], "model versions differ")
            results[suite][name] = rows
            audits.extend(detail)
        run.Lab.passage_cost.cache_clear()
    if smoke:
        table(OUT,"smoke",[d for _,ds,_ in audits for d in ds])
    else:
        report(OUT,results,audits)
    print("DONE",action,OUT)


if __name__=="__main__":
    main()

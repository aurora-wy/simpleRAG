"""Phase 7C. Standard budget, one policy, no answer generation."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
from statistics import mean
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "runs/phase7c"
POLICY = HERE / "solution.py"
os.environ.update(HF_HUB_OFFLINE="1", PYTHONHASHSEED="0", OMP_NUM_THREADS="2",
                  OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
sys.path.insert(0, str(ROOT))
import run
from playback import Playback, check

policy = run.load_policy(POLICY)
SUITES = {"core": 80, "investigation": 24}
ROUTES = policy.MODES
LIMITS = run.PROFILES["standard"]


def config(name):
    cfg = json.loads((HERE/"configs"/(name+".json")).read_bytes())
    check(cfg==dict(retriever="rrf",k1=1.2,b=0.75,bm25_weight=1,rrf_c=60,selection="rank",
          rounds=[16,16],read_cap=6,read_budget=600,planner="fact",read=True,source="rule",
          guide=True,allow_stop=False,packing=name), "Unexpected config "+name)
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
    """Recompute calls and packing through the real course interfaces."""
    q = item["id"]
    tag = lab.suite+"/"+name+"/"+q
    check(row["id"]==q and row["domain"]==item["domain"] and row["kind"]==label["kind"]
          and row["error"] is None and row["prediction"] is None, tag+" invalid row")
    sim = Playback(lab,row)
    chosen = policy.solve(item["question"],sim.public,lab.config)
    n = len(sim.seen)
    check(chosen and chosen==row["selected"] and sim.selections==row["selections"]
          and sim.reranks==row["reranks"] and sim.reads==row["reads"]
          and sim.searches==row["searches"] and sim.calls==row["calls"]
          and [s["k"] for s in sim.searches]==[16,16]
          and len(sim.calls)==len(sim.reads)==1 and row["search_count"]==2
          and sim.count_context(chosen)==row["context_tokens"]<=2000
          and sim.read_tokens==row["read_tokens"]<=600
          and sim.candidates==row["candidate_calls"]==32
          and sim.rerank_pairs==row["rerank_pairs"]==n*(1+int(name in policy.DUAL))<=64,
          tag+" playback mismatch")
    def hits(ids):
        return run.matched_evidence(label,sim.docs,ids)
    first, second = (s["hits"] for s in sim.searches)
    pooled, kept = hits(sim.seen),hits(chosen)
    check([hits(first),pooled]==row["round_evidence_hits"]
          and kept==row["selected_evidence_hits"] and mean(kept)==row["coverage"]
          and all(kept)==row["complete"] and mean(pooled)==row["pool_coverage"]
          and all(pooled)==row["pool_complete"] and hits(sim.reads[0])==row["first_read_evidence_hits"],
          tag+" evidence mismatch")
    return row


def collect(lab, items, labels, paths, name, audit=False, smoke=False):
    suite = lab.suite
    tag = ("smoke_" if smoke else "") + suite + "_" + name
    lab.config = config(name)
    folder = OUT / tag
    pending = not folder.exists()
    if pending:
        check(not audit, "Missing "+tag)
        # Interrupted or OOM jobs remain outside the completed run tree.
        work = ROOT/"runs"/"phase7c_pending"
        work.mkdir(exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=tag+"_", dir=work))
        args = ["run.py","--suite",suite,"--policy","phase7c/solution.py",
                "--config","phase7c/configs/"+name+".json","--answer","none",
                "--budget-profile","standard","--context-budget","2000","--planner-tokens","48",
                "--answer-tokens","120","--device","cuda","--tag","phase7c-"+tag,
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
    for item,row in zip(items,rows,strict=True):
        audit_row(lab,item,labels[item["id"]],row,name)
    if pending:
        stage.rename(folder)
    print(f"{tag} OK | n={len(rows)} | pool={mean(r['pool_coverage'] for r in rows):.2%} | "
          f"in={mean(r['coverage'] for r in rows):.2%} | full={sum(r['complete'] for r in rows)}",flush=True)
    return rows,m


def verify_pair(name, row, base, dual):
    tag = name + "/" + row["id"]
    check(row["id"]==base["id"] and row["searches"]==base["searches"]
          and row["reads"]==base["reads"] and row["calls"][0]["text"]==base["calls"][0]["text"]
          and row["round_evidence_hits"]==base["round_evidence_hits"]
          and row["reranks"]==(dual if name in policy.DUAL else base)["reranks"],
          tag+" candidate or score drift")
    check(set(row["selections"][0]["input"])==set(base["selections"][0]["input"]),
          tag+" pool drift")


def summarize_suite(suite,groups,lab,labels):
    records, changes, ranks = [], [], []
    base = groups["base"]
    payload=[[r["searches"],r["reads"],r["calls"][0]["text"],r["selected"]] for r in base]
    same = hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()==json.loads(
        (HERE/"reference.json").read_bytes())[suite]
    print(suite, "Phase 7B QRule exact trajectory match:",same,flush=True)
    for i,b in enumerate(base):
        q = b["id"]
        first,second = (s["hits"] for s in b["searches"])
        orig = b["selections"][0]["input"]
        local = groups["rrf"][i]["reranks"][-1]
        local_order = policy.sort_scores(local["ids"],dict(zip(local["ids"],local["scores"],strict=True)))
        rp,rs,rl = map(policy.positions,(orig,second,local_order))
        old = b["selected_evidence_hits"]
        for a in ROUTES:
            r = groups[a][i]
            verify_pair(a,r,b,groups["rrf"][i])
            new = r["selected_evidence_hits"]
            dy = r["coverage"]-b["coverage"]
            data = dict(suite=suite,route=a,id=q,domain=b["domain"],kind=b["kind"])
            records.append(dict(**data,sources=b.get("reference_sources",""),
                       pool=b["pool_coverage"],coverage=r["coverage"],base=b["coverage"],delta=dy,
                       complete=r["complete"],gain=difference(old,new),loss=difference(new,old),
                       delta_complete=int(r["complete"])-int(b["complete"]),
                       selected=len(r["selected"]),pairs=r["rerank_pairs"],context=r["context_tokens"],
                       changed=set(b["selected"])!=set(r["selected"]),reference_match=same))
            if old!=new:
                changes.append(dict(**data,delta=dy,gain=difference(old,new),loss=difference(new,old),
                                     added_ids=json.dumps([x for x in r["selected"] if x not in b["selected"]]),
                                     removed_ids=json.dumps([x for x in b["selected"] if x not in r["selected"]])))
        for key in orig:
            support = points([key in g["supports"] for g in labels[q]["evidence"]])
            ranks.append(dict(suite=suite,id=q,passage=key,orig=rp[key],subquery=rl[key],
                         first=first.index(key)+1 if key in first else "",second=rs.get(key,""),
                         tokens=lab.passage_cost(b["domain"],key),points=support,
                         **{a:int(key in groups[a][i]["selected"]) for a in ROUTES}))
    return records,changes,ranks


def report(folder, audits, runtime):
    records = [r for rows,_,_ in audits for r in rows]
    changes = [r for _,rows,_ in audits for r in rows]
    ranks = [r for _,_,rows in audits for r in rows]
    summary,overview = [],[]
    for a in ROUTES:
        combined = []
        cohorts = {}
        for r in records:
            if r["route"]!=a:
                continue
            s = r["suite"]
            categories = ["all"]
            if s=="core":
                categories += [r["kind"], "domain/"+r["domain"]]
                if r["kind"]!="freshstack":
                    categories.append("docs")
                else:
                    categories.append("freshstack/"+r["domain"])
            else:
                categories.append("sources/"+str(r["sources"]))
            for category in categories:
                cohorts.setdefault((s,category),[]).append(r)
        for (s,key),sub in cohorts.items():
            means = {k:mean(x[k] for x in sub) for k in
                     ("pool","coverage","delta","pairs","context","selected")}
            summary.append(dict(route=a,suite=s,group=key,n=len(sub),**means,
                    complete=sum(x["complete"] for x in sub), delta_full=sum(x["delta_complete"] for x in sub),
                    changed=sum(x["changed"] for x in sub),
                    win=sum(x["delta"]>0 for x in sub),loss=sum(x["delta"]<0 for x in sub),
                    tie=sum(x["delta"]==0 for x in sub),
                    points_in=sum(len(x["gain"].split()) for x in sub),
                    points_out=sum(len(x["loss"].split()) for x in sub)))
            if key=="all":
                combined.append(summary[-1])
        x,y = [next(r for r in combined if r["suite"]==s) for s in SUITES]
        public = (x["coverage"]+y["coverage"])/2
        delta = (x["delta"]+y["delta"])/2
        # Reset the single largest gain to zero. Keep both denominators fixed.
        contrib = [(r["delta"]/(2*SUITES[r["suite"]]),r["id"])
                   for r in records if r["route"]==a and r["delta"]>0]
        largest,case = max(contrib,default=(0.0,""))
        overview.append(dict(route=a,core=x["coverage"],investigation=y["coverage"],
                    public_mean=public, delta=delta, largest_gain_case=case,
                    delta_without_largest_gain=delta-largest,mean_without_largest_gain=public-largest,
                    wins=x["win"]+y["win"],losses=x["loss"]+y["loss"],
                    full=x["complete"]+y["complete"],mean_pairs=mean(
                    r["pairs"] for r in records if r["route"]==a)))
    overview.sort(key=lambda x:-x["public_mean"])
    for r in overview:
        print("{route:14s} Core {core:.3%} | Investigation {investigation:.3%} | mean {public_mean:.3%}"
              " | +{wins} -{losses} | net w/o top gain {delta_without_largest_gain:+.3%}".format(**r))
    for name,rows in dict(overview=overview,summary=summary,cases=records,candidates=ranks,runtime=runtime).items():
        table(folder,name,rows)
    with (folder/"changes.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        w = csv.DictWriter(stream,fieldnames=["suite","route","id","domain","kind","delta",
                                             "gain","loss","added_ids","removed_ids"])
        w.writeheader()
        w.writerows(changes)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["smoke","all","audit"])
    action=parser.parse_args().action
    OUT.mkdir(exist_ok=True,parents=True)
    from transformers import AutoTokenizer
    from models import READER
    tok=AutoTokenizer.from_pretrained(READER[0],revision=READER[1],local_files_only=True)
    pins, audits, runtime = None, [], []
    smoke = action=="smoke"
    for suite,size in SUITES.items():
        source,items,labels,paths=run.load_suite(ROOT/"data",suite)
        check(len(items)==size,suite+" size")
        lab=run.Lab(source,tok,policy,{},None,"cpu",2000,suite,LIMITS,48,120)
        results={}
        for name in (["reserve_short"] if smoke else ROUTES):
            rows,m=collect(lab,items[:3] if smoke else items,labels,paths,name,action=="audit",smoke)
            if pins is None:
                pins=m["models"]
            check(pins==m["models"],"model versions differ")
            results[name]=rows
            runtime.append(dict(suite=suite,route=name,seconds=m["total_seconds"],
                                peak_mib=m["peak_gpu_mib"],cache_hits=json.dumps(m["cache_hits"]),
                                cache_misses=json.dumps(m["cache_misses"])))
        if not smoke:
            audits.append(summarize_suite(suite,results,lab,labels))
        run.Lab.passage_cost.cache_clear()
    if not smoke:
        report(OUT,audits,runtime)
    print("DONE",action,OUT)


if __name__=="__main__":
    main()

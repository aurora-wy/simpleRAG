"""Run PJ2 2.5 conditions and independently replay course traces on CPU."""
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
OUT = ROOT/"runs/phase6"
POLICY = HERE/"solution.py"
os.environ.update(HF_HUB_OFFLINE="1", PYTHONHASHSEED="0", OMP_NUM_THREADS="2",
                  OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
sys.path.insert(0,str(ROOT))
import run

policy = run.load_policy(POLICY)
SCHEDULE = dict(two=[8,8],deep=[8,8,8],stop=[8,8,8],wide=[8,16],plain=[8,8,8])


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def table(name, rows):
    with (OUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def launch(name, audit=False, smoke=False):
    tag = "smoke" if smoke else name
    answer = "all" if name in ("two","deep") else "none"
    folder = OUT/tag
    cfg = read(HERE/"configs"/(name+".json"))
    check(cfg==dict(retriever="rrf",k1=1.2,b=0.75,bm25_weight=1,rrf_c=60,selection="rank",
                    rounds=SCHEDULE[name],read_cap=6,guide=name!="plain",allow_stop=name=="stop"),
          name+" configuration changed")
    args = ["run.py","--suite","investigation","--policy","phase6/solution.py",
            "--config","phase6/configs/"+name+".json","--answer",answer,
            "--budget-profile","extended","--context-budget","2000","--planner-tokens","96",
            "--answer-tokens","256","--device","cuda","--tag","phase6-"+tag,"--output","runs/phase6/"+tag]
    if smoke:
        args.extend(["--limit","3"])
    if not audit and not folder.exists():
        command="python -B -u "+shlex.join(args)
        print(command,flush=True)
        with (OUT/"commands.log").open("a",encoding="utf8") as stream:
            print(command,file=stream)
        subprocess.run([sys.executable,"-B","-u",*args],cwd=ROOT,check=True)
    else:
        print("Verifying",folder,flush=True)
    check(all((folder/x).is_file() for x in ("summary.json","traces.jsonl")),
          f"{folder}: missing output. Preserve and move partial folder before retry.")
    s=read(folder/"summary.json")
    m=s["metadata"]
    n=3 if smoke else 24
    check(m["policy_sha256"]==sha(POLICY) and m["config"]==cfg and m["suite"]=="investigation"
          and m["device"]=="cuda" and m["budget_profile"]=="extended" and m["context_budget"]==2000
          and m["limits"]==vars(run.PROFILES["extended"]) and m["answer_style"]=="short"
          and m["answer"]==answer and m["answer_count"]==(n if answer=="all" else 0)
          and m["planner_tokens"]==96 and m["answer_tokens"]==256 and m["question_count"]==n
          and s["results"]["all"]["errors"]==0,tag+": incompatible run or policy errors")
    check(all(sha(ROOT/"data"/k)==v for k,v in m["dataset"].items()),tag+": dataset has changed")
    rows=[json.loads(line) for line in (folder/"traces.jsonl").read_text(encoding="utf8").splitlines()]
    check(len(rows)==n and run.summarize(rows)==s["results"],tag+": metrics differ")
    return m,rows


class Playback(run.Tools):
    """Supply recorded outputs in place of neural calls. Real read and context budgets."""
    def __init__(self,lab,row):
        super().__init__(lab,row["domain"])
        self.row=row

    def search(self,query,k):
        r=self.row["searches"][len(self.searches)]
        q=self.validate_search(query,k)
        check(q==r["query"] and k==r["k"]==len(r["hits"]),self.row["id"]+" query drift")
        return self.record_search(q,k,r["hits"])

    def rerank_scores(self,query,ids):
        x=self.row["reranks"][len(self.reranks)]
        check(x["ids"]==self.require(ids) and x["query"]==self.lab.clip(query,360)
              and len(ids)==len(x["scores"]),self.row["id"]+" score inputs")
        self.reranks.append(x)
        self.rerank_pairs+=len(ids)
        return x["scores"]

    def rewrite(self,question,evidence_ids,instruction):
        x=self.row["calls"][len(self.calls)]
        check(x["phase"]=="rewrite" and x["evidence_ids"]==self.require(evidence_ids)
              and set(evidence_ids)<=self.shown and x["output_tokens"]<=96,self.row["id"]+" evidence drift")
        self.calls.append(x)
        return x["text"]


def verify(name,meta,rows,lab,items,labels):
    cfg=meta["config"]
    lab.config=cfg
    plans=[]
    records={}
    check([r["id"] for r in rows]==list(items)[:len(rows)],name+": question IDs")
    for r in rows:
        q=r["id"]
        tag=name+"/"+q
        trace=[]
        sim=Playback(lab,r)
        chosen=policy._multi(items[q]["question"],sim.public,cfg,trace)
        n=len(sim.searches)
        full=len(cfg["rounds"])
        check(r["error"] is None and r["domain"]==items[q]["domain"] and chosen
              and r["reference_sources"]==labels[q]["reference_sources"]
              and sim.searches==r["searches"] and sim.reads==r["reads"] and sim.reranks==r["reranks"]
              and sim.selections==r["selections"] and chosen==r["selected"]
              and sim.count_context(chosen)==r["context_tokens"]<=2000
              and sim.read_tokens==r["read_tokens"]<=2400 and sim.candidates==r["candidate_calls"]<=24
              and sim.rerank_pairs==r["rerank_pairs"]==len(sim.seen)
              and sim.calls==[c for c in r["calls"] if c["phase"]=="rewrite"]
              and len(trace)==len(sim.calls)==min(n,full-1) and n==r["search_count"]
              and (n==full or (name=="stop" and trace[-1]["action"]!="search")),tag+" playback mismatch")
        gen=meta["answer"]=="all"
        check((r["prediction"] is not None)==gen and len(r["calls"])==len(trace)+int(gen)
              and (not gen or (r["calls"][-1]["phase"]=="answer" and r["answer_output_tokens"]<=256)),
              tag+" generation schedule")
        def hits(ids):
            return run.matched_evidence(labels[q],sim.docs,ids)
        ids=set()
        prev=[False]*len(labels[q]["evidence"])
        for j,s in enumerate(sim.searches):
            ids.update(s["hits"])
            h=hits(ids)
            check(h==r["round_evidence_hits"][j] and
                  [i for i,(a,b) in enumerate(zip(prev,h),1) if b and not a]==r["novel_evidence_by_round"][j],
                  tag+" wrong cumulative evidence")
            prev=h
        check(hits(chosen)==r["selected_evidence_hits"] and mean(hits(chosen))==r["coverage"]
              and all(hits(chosen))==r["complete"] and mean(prev)==r["pool_coverage"]
              and all(prev)==r["pool_complete"],tag+" scoring mismatch")
        for j,t in enumerate(trace):
            plans.append(dict(route=name,id=q,first_full=int(all(r["round_evidence_hits"][0])),
                              evidence_read=points(hits(sim.calls[j]["evidence_ids"])),
                              executed=int(j+1<n),limit=int(sim.calls[j]["finish_reason"]=="length"),**t))
        records[q]=r
    return records,plans


def points(h):
    return " ".join(str(i) for i,v in enumerate(h,1) if v)


def diff(a,b):
    return points([new and not old for old,new in zip(a,b,strict=True)])


def align(allrows):
    for q,deep in allrows["deep"].items():
        for name,rs in allrows.items():
            r=rs[q]
            shared=1 if name in ("plain","wide") else r["search_count"]
            planning=1 if name in ("plain","wide","two") else len(r["reads"])
            tag=f"{name}/{q}"
            check(r["searches"][:shared]==deep["searches"][:shared] and
                  r["reads"][:planning]==deep["reads"][:planning], tag+" common prefix mismatch")
            check(all(r["calls"][j][k]==deep["calls"][j][k] for j in range(planning)
                      for k in ("text","evidence_ids","finish_reason")),tag+" planning mismatch")
            if name=="wide":
                check(r["searches"][1]["query"]==deep["searches"][1]["query"],tag+" wide query changed")
            if name=="stop" and r["search_count"]>1:
                ref=deep if r["search_count"]==3 else allrows["two"][q]
                check(r["selected"]==ref["selected"],tag+" inconsistent stopped context")


def summarize(rows,plans,metas):
    groups={"all":list(rows["deep"])}
    for k in (1,2,3):
        groups[f"sources/{k}"]=[q for q,r in rows["deep"].items() if r["reference_sources"]==k]
    for full in (True,False):
        groups["first_full" if full else "first_missing"]=[
            q for q,r in rows["deep"].items() if all(r["round_evidence_hits"][0])==full]
    report=[]
    stop_summary=[]
    stop_cases=[]
    pairs=[]
    byid={(d["route"],d["id"]):d for d in plans}
    for group,qs in groups.items():
        for name,runrows in rows.items():
            rs=[runrows[q] for q in qs]
            ps=[p for p in plans if p["route"]==name and p["id"] in qs]
            entry=dict(group=group,route=name,n=len(rs))
            for field in ("pool_coverage","pool_complete","coverage","complete","complete_by_round_1",
                          "complete_by_round_2","complete_by_round_3","search_count","candidate_calls",
                          "rerank_pairs","read_tokens","context_tokens","citation_coverage","citation_valid",
                          "answer_format_valid","answer_hit_limit","llm_input_tokens","llm_output_tokens"):
                vals=[r[field] for r in rs if field in r]
                entry[field]=mean(vals) if vals else ""
            entry.update(answers=sum(r["prediction"] is not None for r in rs),
                         plans=len(ps),fallback=sum(d["status"]=="fallback" for d in ps),
                         salvaged=sum(d["status"]=="salvaged" for d in ps),
                         enough=sum(d["enough"] for d in ps),limit=sum(d["limit"] for d in ps),
                         guide=sum(d["executed"] and d["kind"]=="guide" for d in ps),
                         plan_inputs=sum(c["input_tokens"] for r in rs for c in r["calls"] if c["phase"]=="rewrite"),
                         plan_outputs=sum(c["output_tokens"] for r in rs for c in r["calls"] if c["phase"]=="rewrite"),
                         third_new=sum(len(r["novel_evidence_by_round"][2]) for r in rs if r["search_count"]==3),
                         third_kept=sum(r["selected_evidence_hits"][i-1] for r in rs if r["search_count"]==3
                                        for i in r["novel_evidence_by_round"][2]))
            report.append(entry)
        cases=[]
        for q in qs:
            a,b=rows["deep"][q],rows["stop"][q]
            d=byid["stop",q]
            saved=a["search_count"]-b["search_count"]
            cases.append(dict(id=q,first_full=int(all(a["round_evidence_hits"][0])),reason=d["action"],
                model=int(d["action"]=="model"),repeat=int(d["action"]=="repeat"),
                stopped=int(saved>0),after=b["search_count"],saved_searches=saved,
                saved_candidates=a["candidate_calls"]-b["candidate_calls"],
                saved_pairs=a["rerank_pairs"]-b["rerank_pairs"],saved_read=a["read_tokens"]-b["read_tokens"],
                saved_plans=len(a["reads"])-len(b["reads"]),
                lost_pool_complete=int(a["pool_complete"] and not b["pool_complete"]),
                lost_complete=int(a["complete"] and not b["complete"]),
                gained_complete=int(b["complete"] and not a["complete"]),
                lost_pool_points=len(diff(b["round_evidence_hits"][-1],a["round_evidence_hits"][-1]).split()),
                lost_kept_points=len(diff(b["selected_evidence_hits"],a["selected_evidence_hits"]).split()),
                extra_after_full=int(all(a["round_evidence_hits"][0]) and b["search_count"]>1),
                delta_coverage=b["coverage"]-a["coverage"]))
        if group=="all":
            stop_cases=cases
        z=dict(group=group,n=len(qs))
        for key in list(stop_cases[0])[3:-1]:
            if key!="after":
                z[key]=sum(x[key] for x in cases)
        z["mean_delta_coverage"]=mean(x["delta_coverage"] for x in cases) if cases else ""
        stop_summary.append(z)
    for left,right in [("two","deep"),("wide","deep"),("deep","stop"),("plain","deep")]:
        if left not in rows:
            continue
        for q,a in rows[left].items():
            b=rows[right][q]
            ap,bp=a["round_evidence_hits"][-1],b["round_evidence_hits"][-1]
            ak,bk=a["selected_evidence_hits"],b["selected_evidence_hits"]
            pairs.append(dict(pair=left+"->"+right,id=q,sources=a["reference_sources"],
                first_full=int(all(a["round_evidence_hits"][0])),pool_gain=diff(ap,bp),pool_loss=diff(bp,ap),
                kept_gain=diff(ak,bk),kept_loss=diff(bk,ak),delta_pool=b["pool_coverage"]-a["pool_coverage"],
                delta_coverage=b["coverage"]-a["coverage"],delta_complete=int(b["complete"])-int(a["complete"]),
                delta_requests=b["candidate_calls"]-a["candidate_calls"],delta_pairs=b["rerank_pairs"]-a["rerank_pairs"]))
    prefix="" if "plain" in rows else "formal_"
    for name,part in (("summary",report),("plans",plans),("stops",stop_cases),("stop_summary",stop_summary),
                      ("pairs",pairs)):
        table(prefix+name,part)
    details=[]
    for q,r in rows["deep"].items():
        details.append(dict(id=q,sources=r["reference_sources"],first=points(r["round_evidence_hits"][0]),
                            query2=r["searches"][1]["query"],query3=r["searches"][2]["query"],
                            new3=" ".join(map(str,r["novel_evidence_by_round"][2])),
                            stop_reason=byid["stop",q]["action"],stop_round=rows["stop"][q]["search_count"],
                            **{name+"_"+field: points(xs[q]["selected_evidence_hits"] if field=="kept"
                                                      else xs[q]["round_evidence_hits"][-1])
                               for name,xs in rows.items() for field in ("pool","kept")}))
    table(prefix+"cases",details)
    table(prefix+"runtime",[dict(route=name,seconds=m["total_seconds"],peak_mib=m["peak_gpu_mib"],
                                 cache_hits=json.dumps(m["cache_hits"]),cache_misses=json.dumps(m["cache_misses"]))
                             for name,m in metas.items()])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["smoke","formal","all","audit"])
    action=ap.parse_args().action
    OUT.mkdir(parents=True,exist_ok=True)
    from transformers import AutoTokenizer
    from models import READER
    tok=AutoTokenizer.from_pretrained(READER[0],revision=READER[1],local_files_only=True)
    corpora,qs,labels,_=run.load_suite(ROOT/"data","investigation")
    items={x["id"]:x for x in qs}
    lab=run.Lab(corpora,tok,policy,{},None,"cuda",2000,"investigation",run.PROFILES["extended"],96,256)
    check(len(lab.tokens(policy._CHECK))<=180,"planner instruction clipped")
    smoke=action=="smoke"
    names=["deep"] if smoke else [name for name in SCHEDULE if name!="plain" or action!="formal"]
    results,metas,plans={},{},[]
    for name in names:
        m,rs=launch(name,action=="audit",smoke)
        check(not metas or m["models"]==next(iter(metas.values()))["models"],"models changed")
        metas[name]=m
        results[name],extra=verify(name,m,rs,lab,items,labels)
        plans.extend(extra)
        print(f"{name} OK | {len(rs)} cases | pool {mean(x['pool_coverage'] for x in rs):.2%} | "
              f"in {mean(x['coverage'] for x in rs):.2%} | full {sum(x['complete'] for x in rs)} | "
              f"fallback {sum(d['status']=='fallback' for d in extra)}/{len(extra)}",flush=True)
        if smoke:
            table("smoke",plans)
            for d in plans:
                print(d["id"],d["raw"],"->",d["query"])
            check(any(d["status"]!="fallback" for d in plans),"All plans invalid. Inspect smoke.csv.")
        if name in ("wide","plain"):
            align(results)
            summarize(results,plans,metas)
    print("DONE",action,"->",OUT,flush=True)


if __name__=="__main__":
    main()

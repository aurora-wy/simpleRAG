"""Offline checks. Fake neural calls use the real course execution and summary code."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import experiment as e
from experiment import run


class Tokenizer:
    def encode(self, text, **kwargs):
        return text.split()

    def decode(self, tokens):
        return " ".join(tokens)


class Cache:
    def fetch(self, kind, args):
        assert kind == "rewrite"
        return None, dict(text="ENOUGH\ntechnical reference", input_tokens=90,
                          output_tokens=6, finish_reason="stop")


def fake_search(self, query, k):
    query = self.validate_search(query, k)
    ids = list(self.docs)
    start = 0 if not self.searches else 22
    return self.record_search(query, k, ids[start:start+k])


def fake_scores(self, domain, query, ids):
    return [float(len(self.docs[domain][key]["text"]) % 13) for key in ids]


class Tests(unittest.TestCase):
    def test_evidence_states(self):
        docs = [dict(id=str(i), title="doc", text="token " * 200, url="") for i in range(48)]
        item = dict(id="sample", question="Find usage", domain="demo", sample_answer=False)
        label = dict(kind="direct", evidence=[dict(supports=[i]) for i in ("0","22","45")])
        lab = run.Lab({"demo":docs},Tokenizer(),e.policy,e.config("deep"),Cache(),"cpu",2000,"core")
        with patch.object(run.Tools,"search",fake_search), patch.object(run.Lab,"scores",fake_scores):
            row = run.execute(lab,item,label)
        case,plans,details = e.audit_row(lab,item,label,row,"deep")
        self.assertEqual([x["state"] for x in details],["kept","dropped","missed"])
        self.assertEqual([x["first_found"] for x in details],[1,2,""])
        self.assertEqual(case["lost_in_selection"],"2")
        self.assertTrue(plans[-1]["repeat"])
        self.assertEqual(case["delta_third"],0)

    def test_budget(self):
        self.assertEqual(vars(e.LIMITS), dict(searches=3, candidates=32, context=2000,
            read_tokens=1200, rewrites=2, rerank_pairs=64, planner_max=48, answer_max=120))
        for route in e.ROUTES:
            self.assertEqual(sum(e.config(route)["rounds"]),32)
        self.assertEqual({k for k in e.config("deep") if e.config("deep")[k]!=e.config("plain")[k]},
                         {"guide"})

    def test_parser_and_guide(self):
        p = e.policy
        question = "What replaces OldNode after migration?"
        for name, target in [("deep","OldNode migration guide"),("plain","update method")]:
            d = p.next_request(question, [], "ENOUGH\nupdate method", [], 8, e.config(name))
            self.assertEqual((d["action"],d["query"]),("search",target))
        self.assertEqual(p.parse_reply("",question)[2],"fallback")

    @patch.object(run.Tools,"search",fake_search)
    @patch.object(run.Lab,"scores",fake_scores)
    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(e,"OUT",Path(tmp)):
            results, details = {}, []
            for suite in e.SUITES:
                source, items, labels, paths = run.load_suite(e.ROOT/"data",suite)
                self.assertEqual(len(items),e.SUITES[suite])
                lab = run.Lab(source,Tokenizer(),e.policy,{},Cache(),"cpu",2000,suite)
                results[suite] = {}
                for name in e.ROUTES:
                    lab.config = e.config(name)
                    rows = [run.execute(lab, item, labels[item["id"]]) for item in items]
                    for row in rows:
                        self.assertIsNone(row["error"])
                        self.assertLessEqual(row["read_tokens"],1200)
                        if row["reads"]:
                            self.assertLessEqual(sum(lab.passage_cost(row["domain"],i)
                                                     for i in row["reads"][0]),600)
                        row.update(llm_input_tokens=90*len(row["calls"]),
                                   llm_output_tokens=6*len(row["calls"]),planner_hit_limit_calls=0)
                    folder = e.OUT/(suite+"_"+name)
                    folder.mkdir()
                    m = dict(policy_sha256=e.digest(e.POLICY),config=lab.config,suite=suite,
                             device="cuda",budget_profile="standard",limits=vars(e.LIMITS),
                             context_budget=2000,answer_style="short",answer="none",answer_count=0,
                             planner_tokens=48,answer_tokens=120,question_count=len(items),
                             dataset={p.name:e.digest(p) for p in paths})
                    summary = dict(metadata=m,results=run.summarize(rows))
                    (folder/"summary.json").write_text(json.dumps(summary))
                    (folder/"traces.jsonl").write_text("\n".join(map(json.dumps,rows)))
                    with contextlib.redirect_stdout(io.StringIO()):
                        rs,detail,_ = e.collect(lab,items,labels,paths,name,audit=True)
                    results[suite][name]=rs
                    details.extend(detail)
                rows[0]["selected"]=[]
                with self.assertRaises(ValueError):
                    e.audit_row(lab,items[0],labels[items[0]["id"]],rows[0],name)
                run.Lab.passage_cost.cache_clear()
            with contextlib.redirect_stdout(io.StringIO()):
                e.report(e.OUT,results,details)
            for key,n in dict(overview=5,cases=520,plans=624,pairs=728).items():
                with (e.OUT/(key+".csv")).open(encoding="utf-8-sig",newline="") as f:
                    self.assertEqual(len(list(csv.DictReader(f))),n)


if __name__ == "__main__":
    unittest.main()

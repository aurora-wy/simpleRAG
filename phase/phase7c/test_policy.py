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
        return None, dict(text="GAP model version\nQUERY technical reference", input_tokens=90,
                          output_tokens=6, finish_reason="stop")


def fake_search(self, query, k):
    query = self.validate_search(query, k)
    ids = list(self.docs)
    start = 0 if not self.searches else 22
    return self.record_search(query, k, ids[start:start+k])


def fake_scores(self, domain, query, ids):
    return [float(len(self.docs[domain][key]["text"]) % 13) for key in ids]


class Tests(unittest.TestCase):
    def test_priorities(self):
        primary = list("abcdef")
        first, second = list("abc"),list("defa")
        local = e.policy.positions(list("ebfacd"))
        sizes = dict(zip(primary,[200,180,240,300,25,43]))
        def order(mode):
            return e.policy.priority(primary,first,second,local,sizes,2000,mode)
        for m in e.ROUTES:
            self.assertEqual(sorted(order(m)),primary)
            self.assertEqual(e.config(m)["packing"],m)
        self.assertEqual(order("base"),primary)
        self.assertEqual(order("top1")[:2],["a","d"])
        self.assertEqual(order("reserve")[:2],["a","e"])
        self.assertEqual(order("short")[:3],["a","e","f"])
        self.assertEqual(order("top1_short")[:4],["a","d","e","f"])
        self.assertEqual(order("reserve_short")[:3],["a","e","f"])
        self.assertEqual(order("length")[0],"a")
        self.assertNotEqual(order("rrf"),primary)

    def test_overlap(self):
        first=list("abcdef")
        for name in e.ROUTES:
            order=e.policy.priority(first,first,first[:3],e.policy.positions(first),
                                    dict.fromkeys(first,30),2000,name)
            self.assertEqual(order,first)

    @patch.object(run.Tools,"search",fake_search)
    @patch.object(run.Lab,"scores",fake_scores)
    def test_audit(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(e,"OUT",Path(tmp)):
            audits=[]
            for suite in e.SUITES:
                source, items, labels, paths=run.load_suite(e.ROOT/"data",suite)
                self.assertEqual(len(items),e.SUITES[suite])
                items=items[:4]
                lab=run.Lab(source,Tokenizer(),e.policy,{},Cache(),"cpu",2000,suite)
                groups={}
                for name in e.ROUTES:
                    lab.config=e.config(name)
                    rows=[run.execute(lab,item,labels[item["id"]]) for item in items]
                    for item,r in zip(items,rows):
                        self.assertIsNone(r["error"])
                        self.assertEqual(r["rerank_pairs"],64 if name in e.policy.DUAL else 32)
                        e.audit_row(lab,item,labels[item["id"]],r,name)
                    groups[name]=rows
                with contextlib.redirect_stdout(io.StringIO()):
                    audits.append(e.summarize_suite(suite,groups,lab,labels))
                rows[0]["selected"]=[]
                with self.assertRaises(ValueError):
                    e.audit_row(lab,items[0],labels[items[0]["id"]],rows[0],name)
                run.Lab.passage_cost.cache_clear()
            with contextlib.redirect_stdout(io.StringIO()):
                e.report(e.OUT,audits,[dict(route="dummy")])
            for file,n in dict(overview=9,cases=72,candidates=256).items():
                with (e.OUT/(file+".csv")).open(encoding="utf-8-sig",newline="") as f:
                    self.assertEqual(len(list(csv.DictReader(f))),n)

    def test_drift(self):
        ref=dict(id="q",searches=[1,2],reads=[],calls=[dict(text="query")],round_evidence_hits=[],
                 reranks=[],selections=[dict(input=[1,2])])
        with self.assertRaises(ValueError):
            e.verify_pair("base",dict(ref,searches=[1,3]),ref,ref)


if __name__=="__main__":
    unittest.main()

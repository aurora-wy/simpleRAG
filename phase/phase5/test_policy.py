"""Small CPU tests with no model or data dependency. Run from PJ2."""
import unittest
from types import SimpleNamespace

import solution as p


class Fake:
    def __init__(self, plan, suite):
        self.plan = plan
        self.suite = suite
        self.context_budget = 2000
        self.limits = {"read_tokens": 1200}
        self.requests, self.pairs, self.shown = [], 0, []
        self.queries = []

    def search(self, q, k):
        off = 14 if self.requests else 0
        self.requests.append(k)
        self.queries.append(q)
        return list(range(off, off+k))

    def rerank_scores(self, q, ids):
        self.pairs += len(ids)
        return [(-i if q.startswith("Example") else i) for i in ids]

    def describe(self, ids):
        return [dict(id=i, tokens=300) for i in ids]

    def read(self, ids):
        assert len(ids) <= 4
        self.shown = ids
        return [dict(id=i, title="Index", text="NewType") for i in ids]

    def rewrite(self, q, ids, instruction):
        assert ids == self.shown
        return self.plan

    def count_context(self, ids):
        return 300 * len(ids)

    def select(self, q, ids):
        return p.select(q, ids, self, {})


def run(route, raw, suite="core", focus=False, question="Example report"):
    tools = Fake(raw, suite)
    cfg = dict(route=route, read_cap=5, endpoint=focus, guide=focus, fusion="original")
    ids = p.solve(question, tools, cfg)
    assert len(set(ids)) == len(ids) and tools.count_context(ids) <= 2000
    return tools


class PolicyTests(unittest.TestCase):
    def test_control(self):
        raw = "STOP | - | method call"
        a, b, c = [run(route, raw) for route in "ABC"]
        self.assertEqual(a.shown, [])
        self.assertEqual(b.shown, c.shown)
        self.assertEqual(a.queries, b.queries)
        self.assertEqual(b.requests, [16,16])
        self.assertEqual(c.requests, [16])
        self.assertEqual(b.pairs, 30)

    def test_repeat(self):
        raw = "SEARCH | - | Example report"
        self.assertEqual(run("C", raw).requests, [16])
        t = run("C", raw, "incidents", question="Example report\nmore details")
        self.assertEqual(t.queries, ["Example report"]*2)
        self.assertEqual(t.requests, [4,12])

    def test_bad_reply(self):
        for raw in ["STOP", "", "STOP | - | ", "STOP | - | <query>", "STOP | - | short query"]:
            t = run("C", raw, question="Example report\nMore details about the new class")
            self.assertEqual(t.queries[-1], "More details about the new class")
            self.assertEqual(t.requests, [16,16])

    def test_grounded(self):
        t = run("B", "SEARCH | NewType | NewType migration", focus=True)
        self.assertEqual(t.queries[-1], "NewType migration guide")
        self.assertEqual(t.pairs, 60)
        self.assertEqual(run("B","SEARCH | Invented | API name",focus=True).queries[-1], "API name")
        self.assertEqual(run("B","SEARCH | NewType | NewType migration").queries[-1], "NewType migration")

    def test_fusion(self):
        ids = list(range(32))
        a = {i: -i for i in ids}
        order = [31,1,2,3,4,5,6,7,0] + list(range(8,31))
        b = {i: -j for j,i in enumerate(order)}
        low, high = [p.fuse(ids, a, b, mode) for mode in ("rrf5", "rrf60")]
        self.assertLess(low.index(31), low.index(7))
        self.assertGreater(high.index(31), high.index(7))


if __name__ == "__main__":
    unittest.main()

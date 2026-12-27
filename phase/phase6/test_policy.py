"""Run with python -B phase6/test_policy.py. No models required."""
import unittest
import solution as p


class Tools:
    limits = {"read_tokens": 2400}
    context_budget = 2000

    def __init__(self, replies):
        self.replies=iter(replies)
        self.searches=[]
        self.shown=set()
        self.read_cost=0
        self.ranked=set()
        self.plans=[]

    def search(self,q,k):
        self.searches.append((q,k))
        start=6*(len(self.searches)-1)
        return list(range(start,start+k))

    def rerank_scores(self, q, ids):
        assert not set(ids) & self.ranked
        self.ranked.update(ids)
        return [-i for i in ids]

    def describe(self,ids):
        return [dict(id=i,tokens=300) for i in ids]

    def read(self,ids):
        assert not set(ids) & self.shown
        self.shown.update(ids)
        self.read_cost+=300*len(ids)
        assert self.read_cost<=2400
        return [dict(id=i,title="Manual",text="API description") for i in ids]

    def rewrite(self,q,ids,inst):
        assert set(ids)==self.shown
        self.plans.append(ids[:])
        return next(self.replies)

    def count_context(self,ids):
        return len(ids)*300

    def select(self,q,ids):
        assert len(ids)==len(set(ids))==len(self.ranked)
        return p.select(q,ids,self,{})


def trial(ks, stop=False, replies=("MORE\none query", "ENOUGH\nsecond query")):
    t=Tools(replies)
    cfg=dict(rounds=ks,guide=True,read_cap=6,allow_stop=stop)
    result=p.solve("How does the timer work?",t,cfg)
    assert len(result)==6
    return t


class Test(unittest.TestCase):
    def test_budget(self):
        s=trial([8,8,8])
        self.assertEqual(s.read_cost,2400)
        self.assertEqual(len(s.ranked),20)
        self.assertEqual(list(map(len,s.plans)),[4,8])

    def test_shared(self):
        a,b,c=[trial(ks) for ks in ([8,8],[8,8,8],[8,16])]
        self.assertEqual(a.searches,b.searches[:2])
        self.assertEqual(a.searches[1][0],c.searches[1][0])
        self.assertEqual(a.plans,b.plans[:1])

    def test_stop(self):
        self.assertEqual(len(trial([8]*3,True).searches),2)
        self.assertEqual(len(trial([8]*3,True,["ENOUGH\nmore details"]).searches),1)

    def test_repeat(self):
        a=trial([8]*3,True,["MORE\none query"]*2)
        self.assertEqual(len(a.searches),2)
        b=trial([8,16],True,["MORE\nHow does the timer work?"])
        self.assertEqual(len(b.searches),2)

    def test_parser(self):
        self.assertIn("Scale",p.parse_reply("SEARCH | OldBar | NewBar | Scale","x")[1])
        self.assertEqual(p.parse_reply("MORE\nget_size\ncompute_scale","x")[1],"get_size compute_scale")
        for raw in ("", "ENOUGH", "ENOUGH\n<query>", "wrong", "ENOUGH\n-"):
            self.assertFalse(p.parse_reply(raw,"Find KeyName here")[0])
        self.assertEqual(p.parse_reply("ENOUGH\nsignal parameter","q"),(True,"signal parameter","clean"))

    def test_guide(self):
        question="What replaces OldNode after migration?"
        cfg=dict(guide=True,allow_stop=False)
        docs=[dict(title="SDK Migration Guide",text="| OldNode | NewNode |")]
        a=p.next_request(question,[],"MORE\nmethod",[],8,cfg)
        self.assertEqual(a["query"],"OldNode migration guide")
        b=p.next_request(question,docs,"MORE\nmethod",[],8,cfg)
        self.assertEqual(b["query"],"NewNode method")
        self.assertEqual(p.migration_anchor("How does OldNode work?"),"")
        self.assertEqual(p.next_request(question,[],"MORE\nmethod",[],8,dict(cfg,guide=False))["query"],"method")


if __name__=="__main__":
    unittest.main()

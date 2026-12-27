import run

def check(ok, why):
    if not ok:
        raise ValueError(why)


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
              and set(evidence_ids)<=self.shown and x["output_tokens"]<=48,self.row["id"]+" evidence drift")
        self.calls.append(x)
        return x["text"]



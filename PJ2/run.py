"""Run one policy and one configuration against a course evaluation suite."""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import time

import numpy as np

from chunk_lab import build_chunks, evidence_hits as span_hits, intact as intact_spans
from retrieval import IndexView

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Limits:
    searches: int
    candidates: int
    context: int
    read_tokens: int
    rewrites: int
    rerank_pairs: int
    planner_max: int
    answer_max: int


PROFILES = {
    "standard": Limits(3, 32, 2000, 1200, 2, 64, 48, 120),
    "extended": Limits(4, 64, 4096, 2400, 3, 128, 96, 256),
}

ANSWER = """Answer the developer question briefly using these sources. Format the output as
{"answer":"short answer","citations":[1,2]}. Use the source numbers from the input.
If a requested fact cannot be determined, indicate what information is missing."""
OPEN_ANSWER = """Answer the technical question using the supplied sources. Output one JSON object.
Finish the citations array with the numbered sources that directly support your answer, then
write an answer field. Keep the answer within 45 words. Mention unresolved parts explicitly."""
OPEN_PREFIX = '{"citations":['
DETAIL_ANSWER = """Answer the developer's question using the supplied sources. Use one short statement
for each requested action or condition. Include version constraints and exceptions where supported, and
name any unresolved points. Keep the answer within 110 English words. Output one JSON object. Finish the
citations array first with only the numbered sources that actually support your statements, followed
by the answer string."""


def pretty(doc):
    return f"{doc['title']}\n{doc['text']}"


def parse_answer(raw, ids):
    raw = raw.strip()
    if raw.startswith("```") and raw.endswith("```") and "\n" in raw:
        raw = raw.split("\n", 1)[1][:-3].strip()
    try:
        value = json.loads(raw)
        answer = value["answer"]
        numbers = value["citations"]
        if not isinstance(answer, str) or not isinstance(numbers, list):
            raise TypeError
    except (ValueError, KeyError, TypeError):
        return {"answer": "", "citations": [], "format_valid": False}
    citations = []
    for n in numbers:
        if type(n) is int and 1 <= n <= len(ids):
            citations.append(ids[n - 1])
        else:
            citations.append(f"invalid:{n}")
    return {"answer": answer.strip(), "citations": list(dict.fromkeys(citations)), "format_valid": True}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Cache:
    """Memoize fixed model calls. The version and full inputs determine the key."""

    def __init__(self, directory, version):
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self.version = version
        self.db = sqlite3.connect(directory / "inference.sqlite3", timeout=45)
        self.db.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, value TEXT)")
        self.hits = defaultdict(int)
        self.misses = defaultdict(int)

    def fetch(self, phase, inputs):
        key = signature([self.version, phase, inputs])
        row = self.db.execute("SELECT value FROM calls WHERE key = ?", (key,)).fetchone()
        (self.hits if row else self.misses)[phase] += 1
        return key, json.loads(row[0]) if row else None

    def save(self, values):
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO calls VALUES (?, ?)",
                                [(key, json.dumps(value)) for key, value in values])


@lru_cache(maxsize=3)
def fixed_model(name, device):
    from models import E5, Reranker, Reader
    factories = {"encoder": E5, "reranker": lambda device: Reranker("qwen", device), "reader": Reader}
    return factories[name](device)


class Lab:
    def __init__(self, corpora, tokenizer, policy, config, cache, device, context_budget, suite,
                 limits=PROFILES["standard"], planner_tokens=48, answer_tokens=120, answer_style="short"):
        self.corpora = corpora
        self.docs = {domain: {doc["id"]: doc for doc in rows} for domain, rows in corpora.items()}
        self.positions = {domain: {key: i for i, key in enumerate(docs)}
                          for domain, docs in self.docs.items()}
        self.tokenizer, self.policy, self.config = tokenizer, policy, config
        self.cache, self.device, self.context_budget, self.suite = cache, device, context_budget, suite
        self.limits = limits
        self.planner_tokens, self.answer_tokens = planner_tokens, answer_tokens
        self.answer_style = answer_style

    @property
    def encoder(self):
        return fixed_model("encoder", self.device)

    @property
    def reranker(self):
        return fixed_model("reranker", self.device)

    @property
    def reader(self):
        return fixed_model("reader", self.device)

    @lru_cache(maxsize=8)
    def index(self, domain):
        rows = self.corpora[domain]
        path = self.cache.directory / f"index-{signature([self.cache.version, rows])}.npy"
        if not path.is_file():
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as staging:
                temporary = Path(staging.name)
            try:
                np.save(temporary, self.encoder.passages(rows))
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        return IndexView.build(rows, np.load(path, mmap_mode="r"), self.encode_query)

    @lru_cache(maxsize=2048)
    def encode_query(self, query):
        key, value = self.cache.fetch("query", query)
        if value is None:
            value = self.encoder.query(query).tolist()
            self.cache.save([(key, value)])
        vector = np.asarray(value, dtype=np.float32)
        vector.setflags(write=False)
        return vector

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False, verbose=False)

    def clip(self, text, limit):
        values = self.tokens(text)
        return text if len(values) <= limit else self.tokenizer.decode(values[:limit])

    @lru_cache(maxsize=8192)
    def passage_cost(self, domain, key):
        return len(self.tokens(f"[99] {pretty(self.docs[domain][key])}\n\n"))

    def context(self, domain, ids):
        return "\n\n".join(f"[{n}] {pretty(self.docs[domain][key])}" for n, key in enumerate(ids, 1))

    def scores(self, domain, query, ids):
        values, missing = [], []
        for key in ids:
            doc = self.docs[domain][key]
            passage = pretty(doc)
            cache_key, value = self.cache.fetch("rerank", [query, passage])
            if value is None:
                missing.append((len(values), cache_key, passage))
            values.append(value)
        if missing:
            raw = self.reranker.logits(query, [text for _, _, text in missing])
            saved = []
            for (position, cache_key, _), score in zip(missing, raw, strict=True):
                values[position] = score
                saved.append((cache_key, score))
            self.cache.save(saved)
        return values


TOOL_NAMES = ("search", "rerank_scores", "read", "describe", "vectors",
              "count_context", "rewrite", "select")


class PolicyTools:
    """The public per-question tool interface."""

    __slots__ = TOOL_NAMES + ("context_budget", "suite", "limits")

    def __init__(self, tools):
        for name in TOOL_NAMES:
            setattr(self, name, getattr(tools, name))
        self.context_budget = tools.lab.context_budget
        self.suite = tools.lab.suite
        self.limits = asdict(tools.lab.limits)


class Tools:
    def __init__(self, lab, domain):
        self.lab, self.domain = lab, domain
        self.docs = lab.docs[domain]
        self.seen, self.shown = set(), set()
        self.searches, self.reranks, self.reads, self.calls, self.selections = [], [], [], [], []
        self.candidates = self.read_tokens = self.rerank_pairs = 0
        self.public = PolicyTools(self)

    def validate_search(self, query, k):
        limits = self.lab.limits
        if (type(k) is not int or k < 1 or self.candidates + k > limits.candidates
                or len(self.searches) >= limits.searches):
            raise ValueError("search cap exceeded")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("search needs a non-empty query")
        return self.lab.clip(query, 360)

    def search(self, query, k):
        query = self.validate_search(query, k)
        ids = list(self.lab.policy.retrieve(query, self.lab.index(self.domain), k, self.lab.config))
        return self.record_search(query, k, ids)

    def record_search(self, query, k, ids):
        if len(ids) > k or len(set(ids)) != len(ids) or any(key not in self.docs for key in ids):
            raise ValueError("retrieve must return at most k unique IDs from the active index")
        self.candidates += k
        self.seen.update(ids)
        self.searches.append({"query": query, "k": k, "hits": ids})
        return ids

    def require(self, ids):
        keys = list(ids)
        if len(set(keys)) != len(keys) or not set(keys) <= self.seen:
            raise ValueError("use unique IDs from previous search results")
        return keys

    def rerank_scores(self, query, ids):
        keys = self.require(ids)
        if self.rerank_pairs + len(keys) > self.lab.limits.rerank_pairs:
            raise ValueError("reranker pair budget exceeded")
        query = self.lab.clip(query, 360)
        self.rerank_pairs += len(keys)
        scores = self.lab.scores(self.domain, query, keys)
        self.reranks.append({"query": query, "ids": keys, "scores": scores})
        return scores

    def read(self, ids):
        result = []
        for key in self.require(ids):
            cost = self.lab.passage_cost(self.domain, key)
            if self.read_tokens + cost <= self.lab.limits.read_tokens:
                self.read_tokens += cost
                self.shown.add(key)
                result.append(dict(self.docs[key]))
        self.reads.append([doc["id"] for doc in result])
        return result

    def describe(self, ids):
        return [{"id": key, "title": self.docs[key]["title"], "url": self.docs[key]["url"],
                 "tokens": self.lab.passage_cost(self.domain, key)} for key in self.require(ids)]

    def vectors(self, ids):
        keys = self.require(ids)
        rows = [self.lab.positions[self.domain][key] for key in keys]
        return self.lab.index(self.domain).vectors[rows]

    def count_context(self, ids):
        return len(self.lab.tokens(self.lab.context(self.domain, self.require(ids))))

    def rewrite(self, question, evidence_ids, instruction):
        if len(self.calls) >= self.lab.limits.rewrites:
            raise ValueError("rewrite budget exceeded")
        keys = self.require(evidence_ids)
        if not set(keys) <= self.shown:
            raise ValueError("rewrite can only use passages returned by read")
        excerpts = "\n\n".join(pretty(self.docs[key]) for key in keys)
        prompt = (f"Question:\n{self.lab.clip(question, 900)}\n\n"
                  f"Evidence:\n{self.lab.clip(excerpts, self.lab.limits.read_tokens)}")
        instruction = self.lab.clip(instruction, 180)
        key, out = self.lab.cache.fetch("rewrite", ["with_finish_reason", self.lab.planner_tokens, instruction, prompt])
        cached = out is not None
        if not cached:
            out = self.lab.reader.call(instruction, prompt, self.lab.planner_tokens)
            self.lab.cache.save([(key, out)])
        self.calls.append({"phase": "rewrite", "evidence_ids": keys, "cached": cached, **out})
        return out["text"]

    def select(self, question, candidates):
        keys = self.require(candidates)
        result = list(self.lab.policy.select(question, tuple(keys), self.public, self.lab.config))
        return self.record_selection(keys, result)

    def record_selection(self, keys, result):
        if not set(result) <= set(self.require(keys)) or self.count_context(result) > self.lab.context_budget:
            raise ValueError("select must keep a subset of candidates within the context budget")
        self.selections.append({"input": keys, "output": result})
        return result


def matched_evidence(label, docs, ids):
    if label.get("suite") == "chunking":
        return span_hits(label["evidence"], [docs[key] for key in ids])
    ids = set(ids)
    return [bool(ids.intersection(group["supports"])) for group in label["evidence"]]


def execute(lab, item, label):
    question = item["question"]
    tools = Tools(lab, item["domain"])
    began = time.monotonic()
    try:
        if hasattr(lab.policy, "solve_isolated"):
            ids = tools.require(lab.policy.solve_isolated(question, tools, lab.config))
        else:
            ids = tools.require(lab.policy.solve(question, tools.public, lab.config))
        context_tokens = tools.count_context(ids)
        if context_tokens > lab.context_budget:
            raise ValueError("final context exceeds the context budget")
        error = None
    except Exception as exc:
        error, ids, context_tokens = f"{type(exc).__name__}: {exc}", [], 0
    cumulative = set()
    rounds = []
    docs = tools.docs
    for search in tools.searches:
        cumulative.update(search["hits"])
        rounds.append(matched_evidence(label, docs, cumulative))
    selected = matched_evidence(label, docs, ids)
    pool = matched_evidence(label, docs, cumulative)
    row = {"id": item["id"], "domain": item["domain"], "kind": label["kind"],
           "sample_answer": item["sample_answer"],
           "searches": tools.searches, "reranks": tools.reranks, "reads": tools.reads,
           "calls": tools.calls, "selections": tools.selections, "selected": ids,
           "round_evidence_hits": rounds, "selected_evidence_hits": selected,
           "first_read_evidence_hits": matched_evidence(label, docs, tools.reads[0] if tools.reads else []),
           "pool_coverage": sum(pool) / len(pool), "pool_complete": all(pool),
           "coverage": sum(selected) / len(selected), "complete": all(selected),
           "context_tokens": context_tokens, "read_tokens": tools.read_tokens,
           "candidate_calls": tools.candidates, "search_count": len(tools.searches),
           "rerank_pairs": tools.rerank_pairs, "prediction": None, "error": error,
           "policy_seconds": time.monotonic() - began, "answer_seconds": None}
    if label.get("suite") == "investigation":
        row["reference_sources"] = label["reference_sources"]
        row["novel_evidence_by_round"] = [
            [i + 1 for i, hit in enumerate(after) if hit and (step == 0 or not rounds[step - 1][i])]
            for step, after in enumerate(rounds)
        ]
    if label.get("suite") == "chunking":
        intact = intact_spans(label["evidence"], [docs[key] for key in ids])
        row["intact_coverage"] = sum(intact) / len(intact)
    return row


def generate(lab, tasks):
    for is_open in (False, True):
        waiting = []
        if lab.answer_style == "detailed":
            prompt, prefix = DETAIL_ANSWER, OPEN_PREFIX
        else:
            prompt, prefix = (OPEN_ANSWER, OPEN_PREFIX) if is_open else (ANSWER, "")
        for item, row, label in tasks:
            if (row["kind"] == "freshstack") != is_open:
                continue
            ids = row["selected"]
            if not ids:
                finish_answer(lab, row, label, {"text": "", "input_tokens": 0, "output_tokens": 0,
                                              "finish_reason": "empty_context"}, 0, False)
                continue
            body = f"Sources:\n{lab.context(item['domain'], ids)}\n\nQuestion:\n{lab.clip(item['question'], 900)}"
            key, out = lab.cache.fetch("answer", ["with_finish_reason", lab.answer_tokens, prompt, prefix, body])
            if out is None:
                waiting.append((key, body, row, label))
            else:
                finish_answer(lab, row, label, out, 0, True)
        # Group similarly sized prompts to reduce padding without exposing labels to the policy.
        waiting.sort(key=lambda task: task[2]["context_tokens"])
        for offset in range(0, len(waiting), 6):
            batch = waiting[offset:offset + 6]
            tick = time.monotonic()
            answers = list(lab.reader.answer_batch(prompt, [body for _, body, _, _ in batch],
                                                   lab.answer_tokens, prefix))
            elapsed = (time.monotonic() - tick) / len(batch)
            lab.cache.save([(task[0], out) for task, out in zip(batch, answers, strict=True)])
            for (_, _, row, label), out in zip(batch, answers, strict=True):
                finish_answer(lab, row, label, out, elapsed, False)


def finish_answer(lab, row, label, out, seconds, cached):
    row["calls"].append({"phase": "answer", "cached": cached, **out})
    prediction = parse_answer(out["text"], row["selected"])
    ids = set(prediction["citations"])
    valid = bool(ids) and prediction["format_valid"] and bool(prediction["answer"])
    cited = matched_evidence(label, lab.docs[row["domain"]], ids.intersection(row["selected"]))
    row.update(prediction=prediction, answer_seconds=seconds,
               answer_hit_limit=out["finish_reason"] == "length",
               answer_output_tokens=out["output_tokens"],
               citation_valid=valid and ids <= set(row["selected"]),
               citation_coverage=sum(cited) / len(cited) if valid else 0.0,
               answer_format_valid=prediction["format_valid"])


def summarize(rows):
    cohorts = defaultdict(list)
    for row in rows:
        names = ["all", row["kind"], "domain/" + row["domain"]]
        if row.get("sample_answer"):
            names.append("fixed-answer-sample")
        rounds = row["round_evidence_hits"]
        if row["kind"] == "dependent" and rounds and len(rounds[0]) == 2 and rounds[0] == [True, False]:
            names.append("dependent/bridge-only-after-first")
            row["later_hop_recalled"] = rounds[-1][1]
            row["later_hop_selected"] = row["selected_evidence_hits"][1]
        if "reference_sources" in row:
            names.append(f"sources/{row['reference_sources']}")
            for i in range(1, 5):
                if rounds:
                    row[f"complete_by_round_{i}"] = all(rounds[min(i, len(rounds)) - 1])
        for name in names:
            cohorts[name].append(row)
    metrics = ("pool_coverage", "pool_complete", "coverage", "complete", "intact_coverage",
               "citation_coverage", "citation_valid", "answer_format_valid", "answer_hit_limit",
               "answer_output_tokens", "planner_hit_limit_calls", "search_count",
               "candidate_calls", "read_tokens", "context_tokens", "rerank_pairs", "later_hop_recalled",
               "later_hop_selected", "llm_input_tokens", "llm_output_tokens",
               "complete_by_round_1", "complete_by_round_2", "complete_by_round_3", "complete_by_round_4")
    result = {}
    for group, members in cohorts.items():
        stats = {"n": len(members), "errors": sum(row["error"] is not None for row in members)}
        for metric in metrics:
            values = [row[metric] for row in members if row.get(metric) is not None]
            if values:
                stats[metric] = {"mean": sum(values) / len(values), "n": len(values)}
        result[group] = stats
    return result


def load_suite(data, suite, dataset=None, label_file=None):
    if suite == "chunking":
        path = data / "chunking.json"
        source = read_json(path)
        questions = [{"id": q["id"], "question": q["question"], "domain": "godot",
                      "sample_answer": q["sample"]} for q in source["questions"]]
        labels = {q["id"]: {**q, "suite": suite} for q in source["questions"]}
        return source["documents"], questions, labels, [path]
    path = dataset or data / "public.json"
    label_path = label_file or data / "public_labels.json"
    source = read_json(path)
    if suite == "investigation" and dataset is None:
        investigations = data / "investigation.json"
        addon = read_json(investigations)
        questions = [q["item"] for q in addon["cases"]]
        labels = {q["item"]["id"]: q["label"] for q in addon["cases"]}
        corpora = {"godot": source["corpora"]["godot"] + addon["additional_passages"]}
        return corpora, questions, labels, [path, investigations]
    rows = read_json(label_path)
    labels = {row["id"]: row for row in rows if row.get("suite", "core") == suite}
    questions = [q for q in source["questions"] if q["id"] in labels]
    return source["corpora"], questions, labels, [path, label_path]


def load_policy(path):
    sys.path.insert(0, str(path.resolve().parent))
    spec = importlib.util.spec_from_file_location("student_policy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None, *, policy_loader=load_policy, dataset=None, label_file=None, runtime="local",
         allow_private_extended=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("core", "incidents", "chunking", "investigation"), default="core")
    parser.add_argument("--policy", type=Path, default=HERE / "solution.py")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tag", default="run")
    parser.add_argument("--answer", choices=("none", "sample", "all"))
    parser.add_argument("--case", action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--context-budget", type=int)
    parser.add_argument("--budget-profile", choices=PROFILES, default="standard")
    parser.add_argument("--candidate-budget", type=int, help="lower only the cumulative candidate cap in public runs")
    parser.add_argument("--answer-tokens", type=int, default=120)
    parser.add_argument("--answer-style", choices=("short", "detailed"), default="short")
    parser.add_argument("--planner-tokens", type=int, default=48)
    parser.add_argument("--cache-dir", type=Path, default=HERE / ".cache")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if runtime != "local" and args.budget_profile != "standard" and not allow_private_extended:
        parser.error("the extended profile requires the instructor's challenge track")
    limits = PROFILES[args.budget_profile]
    if args.candidate_budget is not None:
        if runtime != "local":
            parser.error("--candidate-budget is for public experiments")
        if not 1 <= args.candidate_budget <= limits.candidates:
            parser.error(f"--candidate-budget must be 1–{limits.candidates} for the {args.budget_profile} profile")
        limits = replace(limits, candidates=args.candidate_budget)
    if args.answer_style == "detailed" and args.budget_profile != "extended":
        parser.error("--answer-style detailed requires the extended profile")
    cache_dir = args.cache_dir.resolve()
    source, questions, labels, paths = load_suite(HERE / "data", args.suite, dataset, label_file)
    if not questions:
        parser.error("empty evaluation suite")
    if args.case:
        by_id = {q["id"]: q for q in questions}
        if set(args.case) - by_id.keys():
            parser.error("unknown case ID for this suite")
        questions = [by_id[key] for key in dict.fromkeys(args.case)]
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        questions = questions[:args.limit]
    if args.check:
        print(f"{args.suite}: {len(questions)} questions, {len(source)} " +
              ("raw documents" if args.suite == "chunking" else "corpora"))
        return
    budget = args.context_budget if args.context_budget is not None else (650 if args.suite == "chunking" else 2000)
    for name, requested, maximum in (("context-budget", budget, limits.context),
                                     ("answer-tokens", args.answer_tokens, limits.answer_max),
                                     ("planner-tokens", args.planner_tokens, limits.planner_max)):
        if not 1 <= requested <= maximum:
            parser.error(f"--{name} must be 1–{maximum} for the {args.budget_profile} profile")
    scope = args.answer or ("sample" if args.suite == "core" else "all")
    if args.output is None:
        args.output = Path("runs") / f"{time.strftime('%Y%m%d-%H%M%S')}-{args.tag}"
    if (args.output / "traces.jsonl").exists():
        parser.error("choose a fresh output directory")
    config = read_json(args.config) if args.config else {}
    if not isinstance(config, dict):
        parser.error("config must contain a JSON object")

    began = time.monotonic()
    import torch
    from transformers import AutoTokenizer
    from models import ENCODER, QWEN_RERANKER, READER
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 23 * 1024**3 / torch.cuda.get_device_properties(0).total_memory))
    tokenizer = AutoTokenizer.from_pretrained(READER[0], revision=READER[1])
    model_pins = [ENCODER, QWEN_RERANKER, READER]
    cache = Cache(cache_dir, [model_pins, torch.__version__, args.device, "course-v3.1"])
    policy = policy_loader(args.policy)
    chunk_stats = None
    if args.suite == "chunking":
        chunks, chunk_stats = build_chunks(source, tokenizer, policy.split, config)
        source = {"godot": chunks}
    lab = Lab(source, tokenizer, policy, config, cache, args.device, budget, args.suite, limits,
              args.planner_tokens, args.answer_tokens, args.answer_style)
    startup = time.monotonic() - began
    rows = [execute(lab, item, labels[item["id"]]) for item in questions]
    chosen = [(q, row, labels[q["id"]]) for q, row in zip(questions, rows, strict=True)
              if scope == "all" or (scope == "sample" and q["sample_answer"])]
    print(f"{args.tag}: retrieval finished ({time.monotonic()-began:.1f}s)", flush=True)
    generate(lab, chosen)
    for row in rows:
        row["llm_input_tokens"] = sum(call["input_tokens"] for call in row["calls"])
        row["llm_output_tokens"] = sum(call["output_tokens"] for call in row["calls"])
        row["planner_hit_limit_calls"] = sum(call["phase"] == "rewrite" and call.get("finish_reason") == "length"
                                             for call in row["calls"])
    results = summarize(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "traces.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    elapsed = time.monotonic() - began
    meta = {"suite": args.suite, "tag": args.tag, "config": config, "context_budget": budget,
            "budget_profile": args.budget_profile, "limits": asdict(limits), "answer_tokens": args.answer_tokens,
            "planner_tokens": args.planner_tokens, "answer_style": args.answer_style,
            "answer": scope, "question_count": len(questions), "answer_count": len(chosen),
            "dataset": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
            "policy_sha256": hashlib.sha256(args.policy.read_bytes()).hexdigest(),
            "models": model_pins, "runtime": runtime, "device": args.device,
            "cache_hits": dict(cache.hits), "cache_misses": dict(cache.misses), "index": chunk_stats,
            "startup_seconds": startup, "total_seconds": elapsed,
            "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1) if args.device == "cuda" else None}
    (args.output / "summary.json").write_text(json.dumps({"metadata": meta, "results": results}, indent=2) + "\n")
    print(f"{args.tag}: {len(rows)} questions, {len(chosen)} answers scheduled, {results['all']['errors']} errors, {elapsed:.1f}s → {args.output}", flush=True)
    cache.db.close()
    if results["all"]["errors"]:
        print("First policy error:", next(row["error"] for row in rows if row["error"]))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

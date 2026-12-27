"""Pinned local neural components for the teacher pilot."""
from functools import lru_cache

import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

ENCODER = ("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3")
QWEN_RERANKER = ("Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473")
MINILM_RERANKER = ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a")
READER = ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554")

QUERY_INSTRUCTION = "Retrieve code or technical documentation that helps answer the user's technical question."


class E5:
    def __init__(self, device):
        self.device = device
        name, rev = ENCODER
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=rev)
        self.model = AutoModel.from_pretrained(name, revision=rev).to(device).eval()

    @torch.inference_mode()
    def encode(self, texts):
        vectors = []
        for start in range(0, len(texts), 64):
            batch = self.tokenizer(texts[start:start + 64], return_tensors="pt", padding=True,
                                   truncation=True, max_length=384).to(self.device)
            mask = batch["attention_mask"].unsqueeze(-1)
            states = self.model(**batch).last_hidden_state
            pooled = (states * mask).sum(1) / mask.sum(1).clamp_min(1)
            vectors.append(torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy())
        return np.concatenate(vectors)

    def passages(self, documents):
        return self.encode(["passage: " + doc["title"] + "\n" + doc["text"] for doc in documents])

    @lru_cache(maxsize=2048)
    def query(self, text):
        return self.encode(["query: " + text])[0]


class Reranker:
    def __init__(self, name, device):
        self.name = name
        self.device = device
        model_name, revision = QWEN_RERANKER if name == "qwen" else MINILM_RERANKER
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        if name == "qwen":
            self.tokenizer.padding_side = "left"
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, revision=revision, torch_dtype=dtype,
            ).to(device).eval()
            self.prefix = self.tokens(
                '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
                'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
                '<|im_start|>user\n'
            )
            self.suffix = self.tokens("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
            self.yes, self.no = [self.tokenizer.convert_tokens_to_ids(word) for word in ("yes", "no")]
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, revision=revision,
            ).to(device).eval()

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    @torch.inference_mode()
    def logits(self, query, passages):
        if self.name == "minilm":
            for start in range(0, len(passages), 16):
                batch = passages[start:start + 16]
                inputs = self.tokenizer([query] * len(batch), batch, max_length=512,
                                        truncation=True, padding=True, return_tensors="pt").to(self.device)
                yield from self.model(**inputs).logits.flatten().float().cpu().tolist()
            return
        heading = self.tokens(f"<Instruct>: {QUERY_INSTRUCTION}\n<Query>: ") + self.tokens(query)[:256]
        heading += self.tokens("\n<Document>: ")
        for start in range(0, len(passages), 8):
            prompts = [self.prefix + heading + self.tokens(doc)[:448] + self.suffix
                       for doc in passages[start:start + 8]]
            inputs = self.tokenizer.pad({"input_ids": prompts}, return_tensors="pt", padding=True).to(self.device)
            logits = self.model(**inputs, logits_to_keep=1).logits[:, -1, :]
            yield from (logits[:, self.yes] - logits[:, self.no]).float().cpu().tolist()


class Reader:
    def __init__(self, device):
        self.device = device
        name, rev = READER
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=rev)
        self.model = AutoModelForCausalLM.from_pretrained(name, revision=rev, torch_dtype=dtype).to(device).eval()
        eos = self.model.generation_config.eos_token_id
        self.stop_tokens = frozenset(eos if isinstance(eos, list) else [eos])

    @torch.inference_mode()
    def call(self, system, user, limit):
        prompts = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tokenizer.apply_chat_template(
            prompts, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        size = inputs.input_ids.shape[-1]
        values = self.model.generate(**inputs, max_new_tokens=limit, do_sample=False,
                                     pad_token_id=self.tokenizer.eos_token_id,
                                     temperature=None, top_p=None, top_k=None)[0][size:]
        reason = "eos" if values.numel() and values[-1].item() in self.stop_tokens else "length"
        return {"text": self.tokenizer.decode(values, skip_special_tokens=True).strip(),
                "input_tokens": size, "output_tokens": values.numel(), "finish_reason": reason}

    @torch.inference_mode()
    def answer_batch(self, system, bodies, limit, prefix=""):
        self.tokenizer.padding_side = "left"
        prompts = [self.tokenizer.apply_chat_template(
            [{"role":"system","content":system},{"role":"user","content":body}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ) + prefix for body in bodies]
        inputs = self.tokenizer(prompts, padding=True, return_tensors="pt",
                                add_special_tokens=False).to(self.device)
        width = inputs.input_ids.shape[-1]
        prefix_sizes = inputs.attention_mask.sum(1).tolist()
        output = self.model.generate(**inputs, max_new_tokens=limit, do_sample=False,
                                     pad_token_id=self.tokenizer.eos_token_id, temperature=None,
                                     top_p=None, top_k=None)[:, width:].tolist()
        for ids,prefix_size in zip(output,prefix_sizes):
            stop = next((i for i, token in enumerate(ids) if token in self.stop_tokens), None)
            length = stop + 1 if stop is not None else len(ids)
            end = ids[:length]
            yield {"text":prefix + self.tokenizer.decode(end,skip_special_tokens=True).strip(),
                   "input_tokens":prefix_size,"output_tokens":length,
                   "finish_reason":"eos" if stop is not None else "length"}

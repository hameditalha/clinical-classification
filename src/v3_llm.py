"""v3: zero-shot open-source LLM with the same 2-step hierarchy (category -> disease).

The LLM gets no training data. For each note:
  1. prompt with the category list        -> one category
  2. prompt with that category's diseases -> top-5 diagnoses
Answers are mapped to dataset labels (exact / normalised / synonym / fuzzy, see llm_prompts.py).

Runs on the fixed 1,000-note evaluation subset and appends to the predictions CSV as it goes,
so an interrupted Colab session resumes where it stopped.

Usage
  python -m src.v3_llm --dry_run --n 5          # CPU, no model: prints prompts + parsing on a stub
  python -m src.v3_llm                          # Colab GPU, Qwen2.5-7B-Instruct in 4-bit
  python -m src.v3_llm --model meta-llama/Llama-3.1-8B-Instruct --no_4bit
  python -m src.v3_llm --backend openrouter --model <vendor/model:free>   # hosted, needs OPENROUTER_API_KEYThen:  python -m src.evaluate --preds reports/v3-llm/predictions.csv --name v3-llm
"""
import argparse
import random
import time

import pandas as pd

from src import config
from src.data import load_diseases, load_split
from src.llm_prompts import (LabelMatcher, category_messages, disease_messages, parse_json,
                             truncate_words)

OUT_DIR = config.REPORTS / "v3-llm"


class HFBackend:
    def __init__(self, model_name, load_4bit=True, max_input_tokens=3500):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {"device_map": "auto", "torch_dtype": torch.float16}
        if load_4bit:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kw).eval()
        self.max_input_tokens = max_input_tokens

    def generate(self, batch_messages, max_new_tokens):
        prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                   for m in batch_messages]
        enc = self.tok(prompts, return_tensors="pt", padding=True, truncation=True,
                       max_length=self.max_input_tokens).to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None,
                                      pad_token_id=self.tok.pad_token_id)
        return self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


class QuotaExhausted(RuntimeError):
    pass


class OpenRouterBackend:
    """Hosted model through OpenRouter's OpenAI-compatible API (e.g. a free ':free' model).

    Needs OPENROUTER_API_KEY in the environment. Requests are sent one at a time and spaced to stay
    under the free-tier per-minute limit; on the daily limit it raises QuotaExhausted, and the run
    resumes from the saved CSV next time.
    """
    URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, model_name, min_interval=3.5, max_retries=6):
        import os
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise SystemExit("set OPENROUTER_API_KEY (https://openrouter.ai/keys)")
        self.model = model_name
        self.headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                        "X-Title": "clinical-classification"}
        self.min_interval, self.max_retries, self._last = min_interval, max_retries, 0.0

    def _post(self, body):
        """POST JSON with the standard library; returns (status, text)."""
        import json
        import urllib.error
        import urllib.request
        req = urllib.request.Request(self.URL, data=json.dumps(body).encode(), headers=self.headers,
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", "replace")

    def _one(self, messages, max_new_tokens):
        import json
        # free models are mostly reasoning models: keep thinking short and hidden, and leave
        # room for it in max_tokens so the JSON answer is not cut off
        body = {"model": self.model, "messages": messages, "temperature": 0,
                "max_tokens": 4096, "reasoning": {"effort": "low"}}
        for attempt in range(self.max_retries):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                status, text = self._post(body)
            except OSError as e:   # network errors, timeouts
                print(f"[openrouter] network error ({e}), retrying", flush=True)
                time.sleep(5 * (attempt + 1))
                continue
            if status == 200:
                data = json.loads(text)
                if "error" in data:   # provider error returned with HTTP 200
                    print(f"[openrouter] {data['error']}, retrying", flush=True)
                    time.sleep(5 * (attempt + 1))
                    continue
                ch = data["choices"][0]
                content = ch["message"].get("content") or ""
                if not content.strip():
                    u = data.get("usage") or {}
                    print(f"[openrouter] empty answer: finish={ch.get('finish_reason')} "
                          f"completion_tokens={u.get('completion_tokens')} "
                          f"reasoning_tokens={(u.get('completion_tokens_details') or {}).get('reasoning_tokens')}",
                          flush=True)
                    if attempt < 2:   # free providers return blank answers now and then: retry twice
                        continue
                return content
            msg = text[:300]
            if status == 429 and "per-day" in msg.lower():
                raise QuotaExhausted(msg)
            if status in (429, 500, 502, 503, 504):
                print(f"[openrouter] HTTP {status}, backing off: {msg[:120]}", flush=True)
                time.sleep(15 * (attempt + 1))
                continue
            raise RuntimeError(f"OpenRouter HTTP {status}: {msg}")
        raise RuntimeError("OpenRouter: too many failed retries")

    def generate(self, batch_messages, max_new_tokens):
        return [self._one(m, max_new_tokens) for m in batch_messages]


class StubBackend:
    """Dry-run backend: returns well-formed (random) answers drawn from the prompt's own list."""

    def generate(self, batch_messages, max_new_tokens):
        outs = []
        for m in batch_messages:
            items = [l[2:] for l in m[-1]["content"].splitlines() if l.startswith("- ")]
            if '"category"' in m[-1]["content"]:
                outs.append('{"category": "%s"}' % random.choice(items))
            else:
                picks = random.sample(items, min(5, len(items)))
                outs.append('{"diagnoses": [%s]}' % ", ".join(f'"{p}"' for p in picks))
        return outs


def run(args):
    random.seed(config.SEED)
    d = load_diseases()
    cats = sorted(d["category"].unique())
    by_cat = d.groupby("category")["disease"].apply(list).to_dict()
    cat_of = d.set_index("disease")["category"].to_dict()
    dis_matcher = LabelMatcher(d["disease"], dict(zip(d["disease"], d["synonyms"])))
    cat_matcher = LabelMatcher(cats, threshold=70)

    ev = load_split("eval")
    ids = pd.read_csv(config.EVAL_SUBSET_CSV)["case_id"]
    notes = ev[ev["case_id"].isin(set(ids))].sort_values("case_id")
    if args.n:
        notes = notes.head(args.n)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / ("dry_run_predictions.csv" if args.dry_run else "predictions.csv")
    done = set()
    if out_path.exists() and not args.dry_run and not args.restart:
        done = set(pd.read_csv(out_path)["case_id"])
    elif out_path.exists():
        out_path.unlink()
    todo = notes[~notes["case_id"].isin(done)]
    print(f"[v3] {len(notes)} notes, {len(done)} already done, {len(todo)} to run -> {out_path}")

    if args.dry_run:
        backend = StubBackend()
    elif args.backend == "openrouter":
        backend = OpenRouterBackend(args.model)
    else:
        backend = HFBackend(args.model, load_4bit=not args.no_4bit)
    try:
        _loop(args, backend, todo, cats, by_cat, cat_of, cat_matcher, dis_matcher, out_path)
    except QuotaExhausted as e:
        print(f"[v3] daily quota reached, progress saved to {out_path}. Re-run later to resume.\n  {e}")
        return
    print(f"[v3] finished -> {out_path}")


def _loop(args, backend, todo, cats, by_cat, cat_of, cat_matcher, dis_matcher, out_path):
    t0 = time.time()
    for s in range(0, len(todo), args.bs):
        batch = todo.iloc[s:s + args.bs]
        texts = [truncate_words(t, config.LLM_MAX_NOTE_WORDS) for t in batch["text"]]

        # step 1: category
        raw_c = backend.generate([category_messages(t, cats) for t in texts], max_new_tokens=40)
        chosen, cat_how = [], []
        for r in raw_c:
            c, how = cat_matcher.match(str(parse_json(r, "category")))
            chosen.append(c or "Other")
            cat_how.append(how)

        # step 2: disease within the chosen category
        raw_d = backend.generate([disease_messages(t, c, by_cat[c]) for t, c in zip(texts, chosen)],
                                 max_new_tokens=160)
        rows = []
        for (_, note), c, ch, rc, rd in zip(batch.iterrows(), chosen, cat_how, raw_c, raw_d):
            answers = parse_json(rd, "diagnoses")
            answers = answers if isinstance(answers, list) else [answers]
            top, hows = [], []
            for a in answers:
                lab, how = dis_matcher.match(str(a), restrict=set(by_cat[c]))
                hows.append(how)
                if lab and lab not in top:
                    top.append(lab)
            top = (top + [""] * 5)[:5]
            rows.append({"case_id": note["case_id"], "true_disease": note["disease"],
                         "true_category": note["category"], "pred_category": c,
                         **{f"top{i+1}": top[i] for i in range(5)},
                         "pred_top1_category": cat_of.get(top[0], ""),
                         "unmatched": int(top[0] == "" or ch == "unmatched"),
                         "category_match": ch, "disease_match": "|".join(hows),
                         "raw_category": rc.strip(), "raw_diseases": rd.strip()})
            if args.dry_run:
                print("=" * 80)
                print(category_messages(texts[0], cats)[-1]["content"][:600], "...\n")
                print(f"raw step1: {rc!r} -> {c} [{ch}]")
                print(f"raw step2: {rd[:200]!r}")
                print(f"top5: {top}  | true: {note['disease']} ({note['category']})")
        pd.DataFrame(rows).to_csv(out_path, mode="a", header=not out_path.exists(), index=False)
        n_done = s + len(batch)
        el = time.time() - t0
        print(f"[v3] {n_done}/{len(todo)} notes  {el/60:.1f} min  (eta {el/n_done*(len(todo)-n_done)/60:.0f} min)",
              flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["hf", "openrouter"], default="hf")
    ap.add_argument("--model", default=None,
                    help=f"hf default: {config.LLM_MODEL}; openrouter: a model id, e.g. a ':free' one")
    ap.add_argument("--no_4bit", action="store_true")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--n", type=int, default=0, help="only the first n subset notes")
    ap.add_argument("--dry_run", action="store_true", help="no model: stub answers, prints prompts")
    ap.add_argument("--restart", action="store_true", help="ignore existing predictions")
    a = ap.parse_args()
    if a.model is None:
        if a.backend == "openrouter" and not a.dry_run:
            ap.error("--backend openrouter needs --model (pick a ':free' model id on openrouter.ai/models)")
        a.model = config.LLM_MODEL
    if a.dry_run:
        a.n = a.n or 5
        a.bs = 1
    run(a)

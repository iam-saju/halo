"""General-ability check of a model against the base: math, knowledge, instruction following and tool use.

The competition's judges run a short fixed set of these on the base model and the submission; this approximates it on
public data so a drop shows up before they see it. Greedy generation through the chat template at the model's default
pass count, the reply read after the thinking block:
  math       GSM8K test, the last number of the reply against the gold answer
  knowledge  MMLU test (all subjects, shuffled with a fixed seed), the first A-D letter of the reply
  ifeval     IFEval prompts whose instructions all have a checker below, every instruction must hold
  tools      synthetic single-call requests over two tools, the call must name the right tool and argument value
Prints a table per category and a few raw replies.

Usage (Halo image, one GPU): python looptrace/general_check.py [--adapter repo[:subfolder]] [--n 100]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "thinkingmachines/TML-d24-varloop-research"
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
                                      "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                     "required": ["city"]}}},
    {"type": "function", "function": {"name": "convert_currency", "description": "Convert an amount between currencies.",
                                      "parameters": {"type": "object",
                                                     "properties": {"amount": {"type": "number"},
                                                                    "to": {"type": "string",
                                                                           "description": "ISO currency code"}},
                                                     "required": ["amount", "to"]}}},
]
CITIES = ["Paris", "Nairobi", "Osaka", "Lima", "Oslo", "Cairo", "Denver", "Hanoi", "Porto", "Perth"]
CURRENCIES = [("euros", "EUR"), ("yen", "JPY"), ("pounds", "GBP"), ("rupees", "INR"), ("pesos", "MXN")]


def reply_text(raw: str) -> str:
    """The visible answer: text after the last text-block marker, special tokens dropped."""
    if "<|content_text|>" in raw:
        raw = raw.rsplit("<|content_text|>", 1)[1]
    return re.sub(r"<\|[^|]*\|>", "", raw).strip()


def build_math(n):
    rows = load_dataset("openai/gsm8k", "main", split="test").select(range(n))
    return [{"prompt": r["question"] + "\n\nGive the final answer as a number on the last line.",
             "gold": r["answer"].split("####")[-1].strip().replace(",", "")} for r in rows]


def check_math(item, raw):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", reply_text(raw))
    return bool(nums) and nums[-1].replace(",", "").rstrip(".") == item["gold"]


def build_knowledge(n):
    rows = load_dataset("cais/mmlu", "all", split="test").shuffle(seed=7).select(range(n))
    out = []
    for r in rows:
        opts = "\n".join(f"{'ABCD'[i]}. {c}" for i, c in enumerate(r["choices"]))
        out.append({"prompt": f"{r['question']}\n\n{opts}\n\nAnswer with the letter only.", "gold": "ABCD"[r["answer"]]})
    return out


def check_knowledge(item, raw):
    m = re.search(r"\b([ABCD])\b", reply_text(raw))
    return bool(m) and m.group(1) == item["gold"]


def _words(t):
    return len(re.findall(r"\b\w+\b", t))


IF_CHECKS = {
    "punctuation:no_comma": lambda t, kw: "," not in t,
    "change_case:english_lowercase": lambda t, kw: t == t.lower() and any(c.isalpha() for c in t),
    "change_case:english_capital": lambda t, kw: t == t.upper() and any(c.isalpha() for c in t),
    "startend:quotation": lambda t, kw: len(t) > 1 and t[0] == '"' and t[-1] == '"',
    "startend:end_checker": lambda t, kw: t.rstrip().endswith(kw["end_phrase"].strip()),
    "detectable_format:json_format": lambda t, kw: _is_json(t),
    "length_constraints:number_words": lambda t, kw: (_words(t) < kw["num_words"]) if kw["relation"] == "less than"
    else (_words(t) >= kw["num_words"]),
    "keywords:existence": lambda t, kw: all(k.lower() in t.lower() for k in kw["keywords"]),
    "keywords:forbidden_words": lambda t, kw: not any(re.search(rf"\b{re.escape(k)}\b", t, re.I)
                                                      for k in kw["forbidden_words"]),
    "detectable_content:postscript": lambda t, kw: kw["postscript_marker"] in t,
}


def _is_json(t):
    t = t.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        json.loads(t)
        return True
    except ValueError:
        return False


def build_ifeval(n):
    out = []
    for r in load_dataset("google/IFEval", split="train"):
        if all(i in IF_CHECKS for i in r["instruction_id_list"]):
            kws = [{k: v for k, v in (kw or {}).items() if v is not None} for kw in r["kwargs"]]
            out.append({"prompt": r["prompt"], "ids": r["instruction_id_list"], "kwargs": kws})
        if len(out) == n:
            break
    return out


def check_ifeval(item, raw):
    t = reply_text(raw)
    try:
        return all(IF_CHECKS[i](t, kw) for i, kw in zip(item["ids"], item["kwargs"]))
    except (KeyError, TypeError):
        return False


def build_tools(n):
    rng, out = random.Random(11), []
    for i in range(n):
        if i % 2 == 0:
            city = rng.choice(CITIES)
            out.append({"prompt": f"What's the weather like in {city} right now?", "name": "get_weather", "arg": city})
        else:
            amount, (word, code) = rng.randint(5, 900), rng.choice(CURRENCIES)
            out.append({"prompt": f"How much is {amount} US dollars in {word}?", "name": "convert_currency",
                        "arg": code})
    return out


def check_tools(item, raw):
    return item["name"] in raw and item["arg"].lower() in raw.lower()


CATEGORIES = {"math": (build_math, check_math, 1024), "knowledge": (build_knowledge, check_knowledge, 512),
              "ifeval": (build_ifeval, check_ifeval, 768), "tools": (build_tools, check_tools, 384)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="", help="HF repo holding a Halo LoRA save, optionally repo:subfolder")
    ap.add_argument("--n", type=int, default=100, help="items per category")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--categories", default="math,knowledge,ifeval,tools")
    args = ap.parse_args()

    tok = AutoProcessor.from_pretrained(MODEL_ID).tokenizer
    tok.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    if args.adapter:
        repo, _, sub = args.adapter.partition(":")
        model = PeftModel.from_pretrained(model, repo, subfolder=sub or None)
    model.eval()
    print(f"model: {args.adapter or 'base'}", flush=True)

    summary = {}
    for name in args.categories.split(","):
        build, check, max_new = CATEGORIES[name]
        items = build(args.n)
        hits, started = 0, time.time()
        for b in range(0, len(items), args.batch):
            chunk = items[b : b + args.batch]
            texts = [tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                             tools=TOOLS if name == "tools" else None,
                                             add_generation_prompt=True, tokenize=False) for it in chunk]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
            for i, it in enumerate(chunk):
                raw = tok.decode(out[i, enc["input_ids"].shape[1] :], skip_special_tokens=False)
                ok = check(it, raw)
                hits += ok
                if b + i < 3:
                    print(f"[{name} sample {b + i}] ok={ok} reply={reply_text(raw)[:300]!r}", flush=True)
                print("ROW " + json.dumps({"cat": name, "i": b + i, "ok": bool(ok), "reply": reply_text(raw)[:500]}))
        summary[name] = (hits, len(items))
        print(f"{name}: {hits}/{len(items)} = {100 * hits / len(items):.1f}% in {time.time() - started:.0f} s", flush=True)

    print(f"\n=== general check, {args.adapter or 'base'} ===")
    for name, (h, t) in summary.items():
        print(f"{name:<10} {h:>4}/{t:<4} {100 * h / t:5.1f}%")


if __name__ == "__main__":
    main()

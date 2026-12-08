"""Build a replay set from the base model's own replies, so answer-only SFT keeps the base model's general skills.

The trained adapters answer GSM8K with a bare number and fall from 94% to about 40% (results/general_*.log). Mixing
the base model's own worked replies into training is meant to keep that behaviour. Sources are training splits only,
disjoint from what general_check.py scores:
  math       GSM8K train, greedy base reply, kept only when its last number matches the gold answer
  knowledge  MMLU auxiliary_train, kept only when the reply's letter matches the gold answer
  chat       databricks-dolly-15k instructions without context, kept when the reply is non-empty
Rows are chat rows in the SFT format (user, assistant = the visible reply after the thinking block).

Usage (Halo image, one GPU): python looptrace/build_replay_data.py --repo sajuofficial/looptrace-replay [--n 800]
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "thinkingmachines/TML-d24-varloop-research"
CARD = """---
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
---
Replay rows: the base model's own greedy replies to GSM8K train, MMLU auxiliary_train and Dolly prompts, filtered
for correctness where a gold answer exists. Mixed into answer-only SFT to keep general ability. Built by
looptrace/build_replay_data.py; private working data.
"""


def reply_text(raw: str) -> str:
    if "<|content_text|>" in raw:
        raw = raw.rsplit("<|content_text|>", 1)[1]
    return re.sub(r"<\|[^|]*\|>", "", raw).strip()


def math_items(n):
    rows = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=3).select(range(n))
    return [("math", r["question"] + "\n\nGive the final answer as a number on the last line.",
             r["answer"].split("####")[-1].strip().replace(",", "")) for r in rows]


def knowledge_items(n):
    rows = load_dataset("cais/mmlu", "auxiliary_train", split="train").shuffle(seed=3).select(range(n))
    out = []
    for r in rows:
        r = r.get("train", r)  # the auxiliary split nests each row under "train"
        opts = "\n".join(f"{'ABCD'[i]}. {c}" for i, c in enumerate(r["choices"]))
        out.append(("knowledge", f"{r['question']}\n\n{opts}\n\nAnswer with the letter only.", "ABCD"[r["answer"]]))
    return out


def chat_items(n):
    rows = load_dataset("databricks/databricks-dolly-15k", split="train").filter(lambda r: not r["context"])
    return [("chat", r["instruction"], None) for r in rows.shuffle(seed=3).select(range(n))]


def keep(cat, gold, reply):
    if not reply:
        return False
    if cat == "math":
        nums = re.findall(r"-?\d[\d,]*\.?\d*", reply)
        return bool(nums) and nums[-1].replace(",", "").rstrip(".") == gold
    if cat == "knowledge":
        m = re.search(r"\b([ABCD])\b", reply)
        return bool(m) and m.group(1) == gold
    return len(reply) < 4000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--n", type=int, default=800, help="prompts per source before filtering")
    ap.add_argument("--batch", type=int, default=48)
    args = ap.parse_args()

    tok = AutoProcessor.from_pretrained(MODEL_ID).tokenizer
    tok.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()

    items = math_items(args.n) + knowledge_items(args.n // 2) + chat_items(args.n // 2)
    rows, started = [], time.time()
    for b in range(0, len(items), args.batch):
        chunk = items[b : b + args.batch]
        max_new = {"math": 1024, "knowledge": 512, "chat": 1024}[chunk[0][0]]
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
                 for _, p, _ in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
        for i, (cat, prompt, gold) in enumerate(chunk):
            reply = reply_text(tok.decode(out[i, enc["input_ids"].shape[1] :], skip_special_tokens=False))
            if keep(cat, gold, reply):
                rows.append({"messages": [{"role": "user", "content": prompt},
                                          {"role": "assistant", "content": reply}], "source": cat})
        print(f"{b + len(chunk)}/{len(items)} prompts, {len(rows)} kept, {time.time() - started:.0f} s", flush=True)

    counts = {c: sum(r["source"] == c for r in rows) for c in ("math", "knowledge", "chat")}
    print("kept per source:", counts, flush=True)
    with tempfile.TemporaryDirectory() as d:
        Path(d, "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        Path(d, "README.md").write_text(CARD)
        api = HfApi()
        api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(folder_path=d, repo_id=args.repo, repo_type="dataset")
    print(f"pushed {len(rows)} rows to {args.repo}")


if __name__ == "__main__":
    main()

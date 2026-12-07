"""Score no-CoT code tracing for the variable-loop model, with or without a LoRA adapter, at 1-5 loop passes.

Every item is scored with one teacher-forced forward pass. An item counts as greedy-correct when the model's top
token matches at every reply position up to the closing `<|end_message|>` (what greedy decoding would print), and
as 100-way-correct when the true answer is the top-ranked of the 100 answer tokens 0-99.

Sets:     baseline (the 320 programs of gen_programs.generate(320, 1, 16, 0)), in_dist and heldout (the `eval`
          config of the private dataset build_sft_data.py wrote), and train (20 programs per depth drawn from the
          training split itself, to tell underfitting from failing to generalise), and copy (240 programs at
          depths 1-12 whose every assignment is a bare copy `b = a`: lookups with no arithmetic), and cruxeval
          (the 800 output-prediction items of cruxeval-org/cruxeval, real Python functions: greedy exact match on
          the whole output; its table's row 1 is the 86 items whose output is an integer 0-99, also scored as a
          100-way choice, row 0 the rest).
Variants: empty_think   prefill `<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>`
          fewshot_empty_think   the same after three solved examples as earlier turns
          natural       prefill `<|message_model|>` only; the reply `<|content_text|>N<|end_message|>` is what
                        the chat template renders for an SFT target, so the first position also measures whether
                        the model skips thinking unprompted (p_text).

Prints one `ROW {json}` line per (set, variant, program, passes) and an accuracy table per (set, variant).
With no options it reruns the original baseline (set baseline, variants empty_think and fewshot_empty_think).
`hf_launch.py score` starts it on HuggingFace Jobs.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

try:
    import carry
    from gen_programs import generate, question
except ImportError:  # on HF Jobs the launcher pastes gen_programs.py and carry.py above this file
    carry = sys.modules[__name__]
    pass

MODEL_ID = "thinkingmachines/TML-d24-varloop-research"
EVAL_DATASET = "sajuofficial/looptrace-nocot-trace"
CRUXEVAL = "cruxeval-org/cruxeval"
PASS_COUNTS = (1, 2, 3, 4, 5)
BATCH = 8  # few-shot prompts are ~4x longer
# Measured 2026-12-03: pre-filling only `<|message_model|><|content_text|>` fails on the base model, which opens with
# "We" (reasoning) on 100% of items, so the empty_think variants pre-fill a closed thinking block.
VARIANTS = {  # name: (prefill after the prompt, reply text before the number)
    "empty_think": ("<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>", ""),
    "fewshot_empty_think": ("<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>",
                            ""),
    "natural": ("<|message_model|>", "<|content_text|>"),
}


def train_sample(per_depth: int = 20, seed: int = 0) -> list[dict]:
    """Training rows, `per_depth` per depth, rebuilt from their chat text into the generator's row fields."""
    by_depth: dict[int, list[dict]] = {}
    for r in load_dataset(EVAL_DATASET, split="train"):
        by_depth.setdefault(r["depth"], []).append(r)
    rng, rows = random.Random(seed), []
    for depth in sorted(by_depth):
        for r in rng.sample(by_depth[depth], per_depth):
            user, reply = r["messages"][0]["content"], r["messages"][1]["content"]
            m = re.fullmatch(r"What is the final value of `(\w+)` after this Python code runs\?\n\n```python\n(.*)\n```"
                             r"\n\nReply with the number only\.", user, re.S)
            row = {"id": r["id"], "query": m.group(1), "code": m.group(2), "answer": reply, "depth": depth,
                   "steps": None, "overwrites": None, "has_loop": "for _ in range" in m.group(2)}
            assert question(row) == user, r["id"]
            rows.append(row)
    return rows


def is_number(answer: str) -> bool:
    """True for an answer that is one of the 100 one-token answers 0-99."""
    return answer.isdigit() and int(answer) < 100 and str(int(answer)) == answer


def load_sets(names: list[str]) -> dict[str, list[dict]]:
    sets = {}
    for name in names:
        if name == "baseline":
            sets[name] = generate(320, 1, 16, 0)[0]
        elif name == "train":
            sets[name] = train_sample()
        elif name == "cruxeval":
            sets[name] = [{"id": r["id"], "answer": r["output"], "depth": int(is_number(r["output"])), "steps": None,
                           "overwrites": None, "has_loop": None,
                           "prompt": (f"What does `f({r['input']})` return?\n\n```python\n{r['code']}\n```\n\n"
                                      "Reply with the returned value only, as a Python literal.")}
                          for r in load_dataset(CRUXEVAL, split="test")]
        elif name == "copy":
            sets[name] = generate(240, 1, 12, 500, copy_only=True)[0]
        else:
            sets[name] = list(load_dataset(EVAL_DATASET, "eval", split=name))
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", help="HF repo holding a Halo LoRA save, optionally repo:subfolder")
    ap.add_argument("--sets", default="baseline")
    ap.add_argument("--variants", default="empty_think,fewshot_empty_think")
    ap.add_argument("--passes", default="1,2,3,4,5", help="loop pass counts to score")
    ap.add_argument("--carry", action="store_true", help="the adapter trains carry.py's gate (CARRY_GATE=1)")
    args = ap.parse_args()
    global PASS_COUNTS
    PASS_COUNTS = tuple(int(c) for c in args.passes.split(","))
    variants = args.variants.split(",")
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        raise SystemExit(f"unknown variants {sorted(unknown)}; choose from {sorted(VARIANTS)}")

    if args.carry:
        carry.install()
    tok = AutoProcessor.from_pretrained(MODEL_ID).tokenizer
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    if args.adapter:
        repo, _, sub = args.adapter.partition(":")
        model = PeftModel.from_pretrained(model, repo, subfolder=sub or None)
        print(f"loaded adapter {args.adapter}", flush=True)
    model.eval()
    base_config = model.get_base_model().config if args.adapter else model.config
    text_config = getattr(base_config, "text_config", base_config)
    if args.carry:
        verify_gated_forward(model, tok)

    def set_passes(count: int) -> None:
        for cfg in {id(c): c for c in (base_config, text_config)}.values():
            if hasattr(cfg, "loop_num_passes"):
                cfg.loop_num_passes = count
            loop = getattr(cfg, "loop_config", None)
            if isinstance(loop, dict) and "num_passes" in loop:
                loop["num_passes"] = count

    shots_pool, _ = generate(48, 2, 7, 1)  # different seed from every scored set
    shots = [next(r for r in shots_pool if r["depth"] == d) for d in (2, 4, 6)]
    history = [m for r in shots for m in ({"role": "user", "content": question(r)},
                                          {"role": "assistant", "content": r["answer"]})]

    # Every answer 0-99 must be one token, so one position gives a 100-way choice.
    cand = [tok(str(v), add_special_tokens=False)["input_ids"] for v in range(100)]
    assert all(len(c) == 1 for c in cand), [str(v) for v, c in enumerate(cand) if len(c) != 1]
    cand_ids = torch.tensor([c[0] for c in cand], device="cuda")
    text_id = tok.convert_tokens_to_ids("<|content_text|>")
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    for set_name, rows in load_sets(args.sets.split(",")).items():
        for v in variants:
            prefill, lead = VARIANTS[v]
            items = []
            for r in rows:
                msgs = (history if v.startswith("fewshot") else []) + [{"role": "user", "content": r.get("prompt") or question(r)}]
                prompt = tok.apply_chat_template(msgs, tokenize=False)
                prefix = tok(prompt + prefill, add_special_tokens=False)["input_ids"]
                reply = tok(lead + r["answer"] + "<|end_message|>", add_special_tokens=False)["input_ids"]
                items.append((r, prefix, reply))
            offset = len(tok(lead, add_special_tokens=False)["input_ids"])  # reply index of the number
            print(f"=== {set_name}/{v}: example ===\n" + tok.decode(items[0][1]) + "\nreply tokens:",
                  [tok.decode([t]) for t in items[0][2]], flush=True)
            score(model, tok, set_passes, cand_ids, text_id, pad, f"{set_name}/{v}", items, offset)


def verify_gated_forward(model, tok) -> None:
    """Install carry.gated_forward after checking it with the gate off matches upstream on a padded batch."""
    text = next(m for m in model.modules() if isinstance(m, carry.inkling.Inkling2LoopTextModel))
    seqs = [tok(f"x = {v}\ny = (x + 3) % 100\n" * (1 + v % 3), add_special_tokens=False)["input_ids"] for v in range(4)]
    width = max(map(len, seqs))
    ids = torch.zeros((len(seqs), width), dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, : len(s)], mask[i, : len(s)] = torch.tensor(s), 1
    ids, mask = ids.cuda(), mask.cuda()
    with torch.no_grad():
        ref = carry.upstream_forward(text, input_ids=ids, attention_mask=mask).last_hidden_state.float()
        ours = carry.gated_forward(text, input_ids=ids, attention_mask=mask, use_gate=False).last_hidden_state.float()
    real = mask.bool()
    diff = (ref - ours)[real].abs().max().item()
    print(f"carry: gated forward with the gate off vs upstream, max abs difference {diff:.3e} "
          f"(scale {ref[real].abs().max().item():.3e}); gate |g| mean/max {carry.stats(text)}", flush=True)
    if diff > 1e-2 * ref[real].abs().max().item():
        raise SystemExit("carry.gated_forward does not match the upstream forward; scores would mean nothing")
    carry.inkling.Inkling2LoopTextModel.forward = carry.gated_forward


def score(model, tok, set_passes, cand_ids, text_id, pad, tag: str, items: list, offset: int) -> None:
    """Score every item at every pass count; print ROW lines and a depth x passes table."""
    results: dict[tuple[int, int], list[bool]] = {}
    greedy: dict[int, list[bool]] = {}
    for count in PASS_COUNTS:
        set_passes(count)
        started = time.time()
        for b in range(0, len(items), BATCH):
            chunk = items[b : b + BATCH]
            seqs = [p + a for _, p, a in chunk]
            width = max(map(len, seqs))
            ids = torch.full((len(seqs), width), pad, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for i, s in enumerate(seqs):  # right padding: real tokens never attend to pads in a causal model
                ids[i, : len(s)] = torch.tensor(s)
                mask[i, : len(s)] = 1
            with torch.no_grad():
                logits = model(input_ids=ids.cuda(), attention_mask=mask.cuda()).logits.float()
            logp = torch.log_softmax(logits, dim=-1)
            for i, (r, p, a) in enumerate(chunk):
                pos = torch.arange(len(p) - 1, len(p) - 1 + len(a), device=logp.device)
                target = torch.tensor(a, device=logp.device)
                top = logp[i, pos].argmax(-1)
                correct = bool((top == target).all())  # what greedy decoding would print
                scores = logp[i, pos[offset], cand_ids]  # 100-way choice among the possible answers
                numeric = is_number(r["answer"])
                choice = int(scores.argmax())
                rank = int((scores > scores[int(r["answer"])]).sum()) if numeric else None
                row = {"tag": tag, "id": r["id"], "passes": count, "depth": r["depth"], "steps": r["steps"],
                       "overwrites": r["overwrites"], "has_loop": r["has_loop"], "answer": r["answer"],
                       "pred_first": tok.decode([int(top[0])]), "greedy_correct": correct,
                       "choice": choice, "correct": choice == int(r["answer"]) if numeric else correct, "rank": rank,
                       "p_numbers": round(float(scores.exp().sum()), 4),
                       "p_text": round(float(logp[i, pos[0], text_id].exp()), 4),
                       "logp": round(float(logp[i, pos, target].sum()), 4)}
                print("ROW " + json.dumps(row), flush=True)
                results.setdefault((count, r["depth"]), []).append(row["correct"])
                greedy.setdefault(count, []).append(correct)
        print(f"{tag} passes={count} done in {time.time() - started:.0f} s", flush=True)

    depths = sorted({d for _, d in results})
    print(f"\n=== {tag} ===")
    print("greedy exact-match (%) by passes:", {c: round(100 * sum(v) / len(v), 1) for c, v in greedy.items()})
    print("\n100-way choice accuracy (%), no written reasoning, chance = 1; rows = depth, columns = passes")
    print("depth " + " ".join(f"{c:>5}" for c in PASS_COUNTS))
    for d in depths:
        print(f"{d:>5} " + " ".join(f"{100 * sum(results[c, d]) / len(results[c, d]):5.0f}" for c in PASS_COUNTS))
    print("  all " + " ".join(
        f"{100 * sum(sum(results[c, d]) for d in depths) / sum(len(results[c, d]) for d in depths):5.1f}"
        for c in PASS_COUNTS))


if __name__ == "__main__":
    main()

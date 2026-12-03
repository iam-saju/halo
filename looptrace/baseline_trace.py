"""Idea C baseline: can the variable-loop model trace code with no written reasoning, and does depth help?

For every program from gen_programs.generate (320 programs, depths 1-16) and every pass count 1-5, the model
gets the question, then its reply is pre-filled straight into the answer slot (`<|message_model|><|content_text|>`),
which skips thinking. One forward pass scores the true answer: the item counts as correct when the model's top
token matches at every answer position and at the closing `<|end_message|>`. That is exactly what greedy
decoding would have produced, without running generate(). The log-probability of the true answer is kept too.

Prints one `ROW {json}` line per (program, passes) and an accuracy table by depth x passes.
Run inside a Halo image; `hf_launch.py trace` starts it on HuggingFace Jobs.
"""

from __future__ import annotations

import json
import time

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

try:
    from gen_programs import generate
except ImportError:  # on HF Jobs the launcher pastes gen_programs.py above this file
    pass

MODEL_ID = "thinkingmachines/TML-d24-varloop-research"
PASS_COUNTS = (1, 2, 3, 4, 5)
N_PROGRAMS, MIN_DEPTH, MAX_DEPTH, SEED = 320, 1, 16, 0
BATCH = 8  # few-shot prompts are ~4x longer
# Measured 2026-12-03: pre-filling only `<|message_model|><|content_text|>` fails, the model opens with "We" (reasoning)
# on 100% of items, at effort 0.9 and 0.0. So the thinking block is pre-filled closed, and one variant adds
# three solved examples (answered with the number only) as earlier chat turns.
PREFILL = "<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>"
VARIANTS = ("empty_think", "fewshot_empty_think")


def question(row: dict) -> str:
    return (f"What is the final value of `{row['query']}` after this Python code runs?\n\n"
            f"```python\n{row['code']}\n```\n\nReply with the number only.")


def main():
    rows, _ = generate(N_PROGRAMS, MIN_DEPTH, MAX_DEPTH, SEED)
    tok = AutoProcessor.from_pretrained(MODEL_ID).tokenizer
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()
    text_config = getattr(model.config, "text_config", model.config)

    def set_passes(count: int) -> None:
        for cfg in {id(c): c for c in (model.config, text_config)}.values():
            if hasattr(cfg, "loop_num_passes"):
                cfg.loop_num_passes = count
            loop = getattr(cfg, "loop_config", None)
            if isinstance(loop, dict) and "num_passes" in loop:
                loop["num_passes"] = count

    # Build (prefix ids, answer ids) once; the prefix ends with special tokens, so splitting there is safe.
    shots_pool, _ = generate(48, 2, 7, SEED + 1)  # different seed, so no overlap with the eval programs
    shots = [next(r for r in shots_pool if r["depth"] == d) for d in (2, 4, 6)]
    history = [m for r in shots for m in ({"role": "user", "content": question(r)},
                                          {"role": "assistant", "content": r["answer"]})]
    items = {v: [] for v in VARIANTS}
    for v in VARIANTS:
        for r in rows:
            msgs = (history if v.startswith("fewshot") else []) + [{"role": "user", "content": question(r)}]
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            prefix = tok(prompt + PREFILL, add_special_tokens=False)["input_ids"]
            answer = tok(r["answer"] + "<|end_message|>", add_special_tokens=False)["input_ids"]
            items[v].append((r, prefix, answer))
        print(f"=== {v}: example prompt + prefill ===\n" + tok.decode(items[v][0][1]) + "\nanswer tokens:",
              [tok.decode([t]) for t in items[v][0][2]], flush=True)

    # Every answer 0-99 must be one token, so one forward gives a 100-way choice at the first answer position.
    cand = [tok(str(v), add_special_tokens=False)["input_ids"] for v in range(100)]
    assert all(len(c) == 1 for c in cand), [str(v) for v, c in enumerate(cand) if len(c) != 1]
    cand_ids = torch.tensor([c[0] for c in cand], device="cuda")
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    for variant in VARIANTS:
        score(model, tok, set_passes, cand_ids, pad, variant, items[variant])


def score(model, tok, set_passes, cand_ids, pad, variant: str, items: list) -> None:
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
                scores = logp[i, pos[0], cand_ids]  # 100-way choice among the possible answers
                choice = int(scores.argmax())
                rank = int((scores > scores[int(r["answer"])]).sum())
                row = {"variant": variant, "id": r["id"], "passes": count, "depth": r["depth"], "steps": r["steps"],
                       "overwrites": r["overwrites"], "has_loop": r["has_loop"], "answer": r["answer"],
                       "pred_first": tok.decode([int(top[0])]), "greedy_correct": correct,
                       "choice": choice, "correct": choice == int(r["answer"]), "rank": rank,
                       "p_numbers": round(float(scores.exp().sum()), 4),
                       "logp": round(float(logp[i, pos, target].sum()), 4)}
                print("ROW " + json.dumps(row), flush=True)
                results.setdefault((count, r["depth"]), []).append(row["correct"])
                greedy.setdefault(count, []).append(correct)
        print(f"{variant} passes={count} done in {time.time() - started:.0f} s", flush=True)

    depths = sorted({d for _, d in results})
    print(f"\n=== {variant} ===")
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

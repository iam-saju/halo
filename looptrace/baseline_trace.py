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
BATCH = 16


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
    items = []
    for r in rows:
        prompt = tok.apply_chat_template([{"role": "user", "content": question(r)}],
                                         add_generation_prompt=True, tokenize=False)
        prefill = "<|content_text|>" if prompt.endswith("<|message_model|>") else "<|message_model|><|content_text|>"
        prefix = tok(prompt + prefill, add_special_tokens=False)["input_ids"]
        answer = tok(r["answer"] + "<|end_message|>", add_special_tokens=False)["input_ids"]
        items.append((r, prefix, answer))
    print("example prompt + prefill:\n" + tok.decode(items[0][1]) + "\nanswer tokens:",
          [tok.decode([t]) for t in items[0][2]], flush=True)

    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    results: dict[tuple[int, int], list[bool]] = {}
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
                correct = bool((top == target).all())
                row = {"id": r["id"], "passes": count, "depth": r["depth"], "steps": r["steps"],
                       "overwrites": r["overwrites"], "has_loop": r["has_loop"], "answer": r["answer"],
                       "pred_first": tok.decode([int(top[0])]), "correct": correct,
                       "logp": round(float(logp[i, pos, target].sum()), 4)}
                print("ROW " + json.dumps(row), flush=True)
                results.setdefault((count, r["depth"]), []).append(correct)
        print(f"passes={count} done in {time.time() - started:.0f} s", flush=True)

    depths = sorted({d for _, d in results})
    print("\naccuracy (%), no written reasoning; rows = depth, columns = passes")
    print("depth " + " ".join(f"{c:>5}" for c in PASS_COUNTS))
    for d in depths:
        print(f"{d:>5} " + " ".join(f"{100 * sum(results[c, d]) / len(results[c, d]):5.0f}" for c in PASS_COUNTS))
    print("  all " + " ".join(
        f"{100 * sum(sum(results[c, d]) for d in depths) / sum(len(results[c, d]) for d in depths):5.1f}"
        for c in PASS_COUNTS))


if __name__ == "__main__":
    main()

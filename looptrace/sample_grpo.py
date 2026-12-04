"""Sample answers from a trained adapter and write an offline-GRPO dataset of them (step 3 of the plan).

For each RL prompt (sajuofficial/looptrace-frontier, config rl_prompts) one forward pass at the chosen loop pass count
gives the model's distribution over the 100 one-token answers after `<|content_text|>`, the natural reply format.
`--k` answers are drawn from it (temperature `--temperature`); each scores 1 if correct, else 0. A row is one group:
the prompt, its k completions and their rewards. Groups whose k rewards tie carry no advantage and are dropped.
`hf_launch.py sample` starts it on HuggingFace Jobs, gen_programs.py pasted above.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

try:
    from gen_programs import question
except ImportError:  # on HF Jobs the launcher pastes gen_programs.py above this file
    pass

MODEL_ID = "thinkingmachines/TML-d24-varloop-research"
PROMPTS = ("sajuofficial/looptrace-frontier", "rl_prompts")
BATCH = 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="repo[:subfolder] of the policy's LoRA adapter")
    ap.add_argument("--push", required=True, help="private HF dataset repo for the groups")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()

    tok = AutoProcessor.from_pretrained(MODEL_ID).tokenizer
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    repo, _, sub = args.adapter.partition(":")
    model = PeftModel.from_pretrained(model, repo, subfolder=sub or None).eval()
    for cfg in {id(c): c for c in (model.get_base_model().config,
                                   getattr(model.get_base_model().config, "text_config", None)) if c}.values():
        if hasattr(cfg, "loop_num_passes"):
            cfg.loop_num_passes = args.passes
        if isinstance(getattr(cfg, "loop_config", None), dict) and "num_passes" in cfg.loop_config:
            cfg.loop_config["num_passes"] = args.passes

    cand = [tok(str(v), add_special_tokens=False)["input_ids"] for v in range(100)]
    assert all(len(c) == 1 for c in cand)
    cand_ids = torch.tensor([c[0] for c in cand], device="cuda")
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    gen = torch.Generator(device="cuda").manual_seed(0)

    rows = list(load_dataset(*PROMPTS, split="train"))
    groups, stats = [], defaultdict(lambda: [0, 0, 0])  # depth: [correct samples, samples, kept groups]
    for b in range(0, len(rows), BATCH):
        chunk = rows[b : b + BATCH]
        msgs = [[{"role": "user", "content": question(r)}] for r in chunk]
        seqs = [tok(tok.apply_chat_template(m, tokenize=False) + "<|message_model|><|content_text|>",
                    add_special_tokens=False)["input_ids"] for m in msgs]
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        with torch.no_grad():
            logits = model(input_ids=ids.cuda(), attention_mask=mask.cuda()).logits.float()
        last = torch.tensor([len(s) - 1 for s in seqs], device="cuda")
        probs = torch.softmax(logits[torch.arange(len(seqs)), last][:, cand_ids] / args.temperature, dim=-1)
        draws = torch.multinomial(probs, args.k, replacement=True, generator=gen).tolist()
        for r, m, d in zip(chunk, msgs, draws):
            rewards = [float(a == int(r["answer"])) for a in d]
            st = stats[r["depth"]]
            st[0] += int(sum(rewards))
            st[1] += len(rewards)
            if 0 < sum(rewards) < len(rewards):
                st[2] += 1
                groups.append({"prompt": m, "completions": [[{"role": "assistant", "content": str(a)}] for a in d],
                               "rewards": rewards, "id": r["id"], "depth": r["depth"]})
    for d, (c, n, kept) in sorted(stats.items()):
        print(f"depth {d}: sample accuracy {100 * c / n:.1f}%, mixed-reward groups kept {kept}", flush=True)
    print(f"{len(groups)} of {len(rows)} groups kept", flush=True)

    api = HfApi()
    api.create_repo(args.push, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(args.push, repo_type="dataset").private:
        raise SystemExit(f"{args.push} is public; refusing to upload")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "train.jsonl").write_text("".join(json.dumps(g) + "\n" for g in groups))
        api.upload_folder(repo_id=args.push, repo_type="dataset", folder_path=tmp,
                          commit_message=f"groups sampled from {args.adapter} at {args.passes} passes")
    print(f"pushed to {args.push}", flush=True)


if __name__ == "__main__":
    main()

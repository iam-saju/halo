"""Build the frontier SFT set and the RL prompt set, and upload them to a private dataset.

  train.jsonl       25,000 answer-only chat rows at depths 2-8 (where the trained models are just failing),
                    answers balanced within each depth, the format of the no-CoT train split
  rl_prompts.jsonl  3,000 programs at depths 2-6 in the generator's raw row format, for sample_grpo.py

No program repeats one of the no-CoT dataset (train and every eval split), the baseline or the few-shot pool.

Usage:
  python looptrace/build_frontier_data.py /tmp/looptrace/data /tmp/looptrace/frontier sajuofficial/looptrace-frontier
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi

from build_sft_data import BASELINE, FEWSHOT_POOL, chat_row, write_jsonl
from gen_programs import generate

CARD = """---
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
- config_name: rl_prompts
  data_files:
  - split: train
    path: rl_prompts.jsonl
---
Frontier no-CoT tracing data: 25,000 answer-only rows at depths 2-8, and 3,000 RL prompts at depths 2-6. Disjoint
from looptrace-nocot-trace. Built by looptrace/build_frontier_data.py; private working data.
"""


def main():
    data, out, repo = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    out.mkdir(parents=True, exist_ok=True)
    taken = {r["code"] for spec in (BASELINE, FEWSHOT_POOL) for r in generate(**spec)[0]}
    for name in ("test_in.jsonl", "test_heldout.jsonl", "test_big.jsonl"):
        taken |= {json.loads(line)["code"] for line in (data / name).read_text().splitlines()}
    for line in (data / "train.jsonl").read_text().splitlines():
        taken.add(re.search(r"```python\n(.*)\n```", json.loads(line)["messages"][0]["content"], re.S).group(1))

    train, _ = generate(25_004, 2, 8, 600, exclude=frozenset(taken), balance_answers=True)
    taken |= {r["code"] for r in train}
    rl, _ = generate(3_000, 2, 6, 700, exclude=frozenset(taken))
    for prefix, rows in (("frontier", train), ("rl", rl)):
        for r in rows:
            r["id"] = f"{prefix}-{r['id']}"
    assert not {r["code"] for r in train} & {r["code"] for r in rl}
    write_jsonl(out / "train.jsonl", [chat_row(r) for r in train])
    write_jsonl(out / "rl_prompts.jsonl", rl)
    (out / "README.md").write_text(CARD)
    print(f"train {len(train)} rows, depths {dict(sorted(Counter(r['depth'] for r in train).items()))}")
    print(f"rl_prompts {len(rl)} rows, depths {dict(sorted(Counter(r['depth'] for r in rl).items()))}")

    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type="dataset").private:
        raise SystemExit(f"{repo} is public; refusing to upload")
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(out),
                      allow_patterns=["train.jsonl", "rl_prompts.jsonl", "README.md"], commit_message="frontier data")
    print(f"uploaded to https://huggingface.co/datasets/{repo} (private)")


if __name__ == "__main__":
    main()

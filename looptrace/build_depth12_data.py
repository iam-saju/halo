"""Build the training set for pass supervision v2 (depths 1-12, weighted to the deep end), and upload it privately.

  4,000 programs at depths 9-12: every depth 9-12 row of looptrace-nocot-trace train, topped up with fresh
         programs (seed 800) to 1,000 per depth
  2,000 programs at depths 1-8: a seeded sample of that split's depth 1-8 rows (the v1 run saw all of them)

Fresh programs repeat no program of the no-CoT dataset (train and every eval split), the frontier set, the baseline
or the few-shot pool. Held-out depths 13-20 stay unseen.

Usage:
  python looptrace/build_depth12_data.py /tmp/looptrace/nocot /tmp/looptrace/frontier/train.jsonl \
      /tmp/looptrace/d1to12 sajuofficial/looptrace-depth1to12
"""

from __future__ import annotations

import json
import random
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
---
Training set for pass-aligned step supervision v2: 4,000 answer-only programs at depths 9-12 (1,000 per depth) and
2,000 at depths 1-8. Depths 13-20 stay unseen. Built by looptrace/build_depth12_data.py; private working data.
"""
CODE = re.compile(r"```python\n(.*)\n```", re.S)


def main():
    nocot, frontier, out, repo = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    out.mkdir(parents=True, exist_ok=True)
    train = [json.loads(line) for line in (nocot / "train.jsonl").read_text().splitlines()]
    taken = {r["code"] for spec in (BASELINE, FEWSHOT_POOL) for r in generate(**spec)[0]}
    for name in ("test_in.jsonl", "test_heldout.jsonl", "test_big.jsonl"):
        taken |= {json.loads(line)["code"] for line in (nocot / name).read_text().splitlines()}
    for row in [*train, *map(json.loads, frontier.read_text().splitlines())]:
        taken.add(CODE.search(row["messages"][0]["content"]).group(1))

    deep = [r for r in train if r["depth"] >= 9]
    have = Counter(r["depth"] for r in deep)
    need = max(1000 - have[d] for d in range(9, 13))
    fresh, _ = generate(4 * need, 9, 12, 800, exclude=frozenset(taken), balance_answers=True)
    for d in range(9, 13):
        deep += [chat_row({**r, "id": f"d12-{r['id']}"}) for r in fresh if r["depth"] == d][: 1000 - have[d]]
    shallow = random.Random(801).sample([r for r in train if r["depth"] <= 8], 2000)
    rows = deep + shallow
    random.Random(802).shuffle(rows)
    assert len({CODE.search(r["messages"][0]["content"]).group(1) for r in rows}) == len(rows) == 6000
    write_jsonl(out / "train.jsonl", rows)
    (out / "README.md").write_text(CARD)
    print(f"{len(rows)} rows, depths {dict(sorted(Counter(r['depth'] for r in rows).items()))}")

    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type="dataset").private:
        raise SystemExit(f"{repo} is public; refusing to upload")
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(out),
                      allow_patterns=["train.jsonl", "README.md"], commit_message="depth 1-12 data for pass supervision v2")
    print(f"uploaded to https://huggingface.co/datasets/{repo} (private)")


if __name__ == "__main__":
    main()

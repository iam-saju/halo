"""Write a tiny offline-GRPO dataset that exercises Halo's offline GRPO path on Inkling, and upload it privately.

Each row is one training program at depths 2-6 with 8 completions: the true answer (reward 1) and 7 distinct wrong
numbers (reward 0). The answers are not the model's own samples; the set tests the pipeline only.

Usage:
  python looptrace/build_grpo_smoke.py /tmp/looptrace/data/train.jsonl sajuofficial/looptrace-grpo-smoke
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROWS = 64
GROUP = 8


def main():
    train, repo = Path(sys.argv[1]), sys.argv[2]
    rng = random.Random(0)
    pool = [r for r in map(json.loads, train.read_text().splitlines()) if 2 <= r["depth"] <= 6]
    rows = []
    for r in rng.sample(pool, ROWS):
        answer = int(r["messages"][1]["content"])
        wrong = rng.sample([v for v in range(100) if v != answer], GROUP - 1)
        answers = [answer, *wrong]
        rng.shuffle(answers)
        rows.append({"prompt": r["messages"][:1],
                     "completions": [[{"role": "assistant", "content": str(a)}] for a in answers],
                     "rewards": [float(a == answer) for a in answers]})
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type="dataset").private:
        raise SystemExit(f"{repo} is public; refusing to upload")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=tmp, commit_message="grpo smoke rows")
    print(f"{len(rows)} rows of {GROUP} completions uploaded to {repo} (private)")


if __name__ == "__main__":
    main()

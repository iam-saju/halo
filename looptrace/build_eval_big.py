"""Add a larger evaluation split to the private no-CoT dataset: 100 fresh programs per depth at depths 1-12.

The `eval/in_dist` split holds 20 per depth, too few to tell a 10-point difference from noise. `eval/big` excludes
every program of the train, test_in, test_heldout, baseline and few-shot sets.

Usage:
  python looptrace/build_eval_big.py /tmp/looptrace/data sajuofficial/looptrace-nocot-trace
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from huggingface_hub import HfApi

from build_sft_data import BASELINE, FEWSHOT_POOL, write_jsonl
from gen_programs import generate

SEED = 400
PER_DEPTH = 100
QUESTION_CODE = re.compile(r"```python\n(.*)\n```", re.S)


def main():
    folder, repo = Path(sys.argv[1]), sys.argv[2]
    taken = {r["code"] for spec in (BASELINE, FEWSHOT_POOL) for r in generate(**spec)[0]}
    for name in ("test_in.jsonl", "test_heldout.jsonl"):
        taken |= {json.loads(line)["code"] for line in (folder / name).read_text().splitlines()}
    for line in (folder / "train.jsonl").read_text().splitlines():
        taken.add(QUESTION_CODE.search(json.loads(line)["messages"][0]["content"]).group(1))
    rows, _ = generate(12 * PER_DEPTH, 1, 12, SEED, exclude=frozenset(taken))
    for r in rows:
        r["id"] = f"big-{r['id']}"
    assert not {r["code"] for r in rows} & taken
    write_jsonl(folder / "test_big.jsonl", rows)
    card = (folder / "README.md").read_text()
    if "test_big.jsonl" not in card:
        card = card.replace("    path: test_heldout.jsonl\n",
                            "    path: test_heldout.jsonl\n  - split: big\n    path: test_big.jsonl\n")
        (folder / "README.md").write_text(card)
    api = HfApi()
    if not api.repo_info(repo, repo_type="dataset").private:
        raise SystemExit(f"{repo} is public; refusing to upload")
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(folder),
                      allow_patterns=["test_big.jsonl", "README.md"], commit_message="eval/big: 100 programs per depth")
    print(f"{len(rows)} programs uploaded as eval/big")


if __name__ == "__main__":
    main()

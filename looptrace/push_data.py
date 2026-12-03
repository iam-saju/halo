"""Upload the splits written by build_sft_data.py to a private HuggingFace dataset.

The card declares two configs so the loader never guesses splits from file names: `default` (split `train`, the
chat rows Halo SFT reads) and `eval` (splits `in_dist` and `heldout`, raw generator rows for scoring).

Usage:
  python looptrace/push_data.py /tmp/looptrace/data sajuofficial/looptrace-nocot-trace
"""

from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import HfApi

CARD = """---
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
- config_name: eval
  data_files:
  - split: in_dist
    path: test_in.jsonl
  - split: heldout
    path: test_heldout.jsonl
---
No-CoT code tracing: small Python programs (arithmetic mod 100), one question per program about a variable's
final value, answered with the number only. `train`: depths 1-12. `eval/in_dist`: fresh programs at depths 1-12.
`eval/heldout`: depths 13-20. Built by looptrace/build_sft_data.py; private working data.
"""


def main():
    folder, repo = Path(sys.argv[1]), sys.argv[2]
    names = ("train.jsonl", "test_in.jsonl", "test_heldout.jsonl")
    missing = [n for n in names if not (folder / n).is_file()]
    if missing:
        raise SystemExit(f"{folder} lacks {missing}; run build_sft_data.py first")
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type="dataset").private:
        raise SystemExit(f"{repo} exists and is public; refusing to upload")
    (folder / "README.md").write_text(CARD)
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(folder),
                      allow_patterns=[*names, "README.md"], commit_message="no-CoT trace splits")
    print(f"uploaded to https://huggingface.co/datasets/{repo} (private)")


if __name__ == "__main__":
    main()

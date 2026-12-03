"""Build the no-CoT code-tracing SFT set and its evaluation splits from gen_programs.

Splits (each program text appears in exactly one, and none repeats the 320-program baseline set or its
few-shot pool):
  train.jsonl          depths 1-12, answers balanced over 0-99 within each depth, chat rows for Halo SFT
  test_in.jsonl        fresh programs at the trained depths 1-12 (memorisation check)
  test_heldout.jsonl   depths 13-20, never trained on (length generalisation)

A train row is {"messages": [user question, assistant number], "id", "depth"}. The assistant turn carries no
reasoning, so Inkling's template renders it as `<|message_model|><|content_text|>N<|end_message|>`: an answer with
no thinking block at all. Test rows keep the generator's raw fields for the scoring script.

Usage:
  python looptrace/build_sft_data.py --out /tmp/looptrace/data --n-train 9996
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from gen_programs import generate, question

BASELINE = dict(n=320, min_depth=1, max_depth=16, seed=0)   # baseline_trace.py's eval set
FEWSHOT_POOL = dict(n=48, min_depth=2, max_depth=7, seed=1)  # baseline_trace.py's few-shot examples
SPLIT_SEEDS = {"train": 100, "test_in": 200, "test_heldout": 300}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def chat_row(row: dict) -> dict:
    return {"messages": [{"role": "user", "content": question(row)},
                         {"role": "assistant", "content": row["answer"]}],
            "id": row["id"], "depth": row["depth"]}


def summarize(name: str, rows: list[dict]) -> None:
    answers = Counter(int(r["answer"]) for r in rows)
    decades = [sum(v for a, v in answers.items() if a // 10 == d) for d in range(10)]
    print(f"{name}: {len(rows)} rows, depths {dict(sorted(Counter(r['depth'] for r in rows).items()))}")
    print(f"  answers: {len(answers)} distinct, most common {answers.most_common(3)}, per decade {decades}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=9996, help="rows over depths 1-12 (a multiple of 12)")
    ap.add_argument("--n-test-per-depth", type=int, default=20)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    taken = {r["code"] for spec in (BASELINE, FEWSHOT_POOL) for r in generate(**spec)[0]}
    splits = {}
    for name, (lo, hi, n, balance) in {
        "train": (1, 12, args.n_train, True),
        "test_in": (1, 12, 12 * args.n_test_per_depth, False),
        "test_heldout": (13, 20, 8 * args.n_test_per_depth, False),
    }.items():
        rows, _ = generate(n, lo, hi, SPLIT_SEEDS[name], exclude=frozenset(taken), balance_answers=balance)
        for r in rows:
            r["id"] = f"{name}-{r['id']}"
        taken |= {r["code"] for r in rows}
        splits[name] = rows
        summarize(name, rows)

    codes = [r["code"] for rows in splits.values() for r in rows]
    assert len(codes) == len(set(codes)), "a program appears in two splits"

    write_jsonl(out / "train.jsonl", [chat_row(r) for r in splits["train"]])
    write_jsonl(out / "test_in.jsonl", splits["test_in"])
    write_jsonl(out / "test_heldout.jsonl", splits["test_heldout"])
    for f in sorted(out.glob("*.jsonl")):
        print(f"wrote {f} ({f.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

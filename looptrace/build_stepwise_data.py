"""Build the stepwise-internalisation curriculum (idea C) from the no-CoT training split, and upload it.

Following Deng et al. 2024 ("From Explicit CoT to Implicit CoT", arXiv 2405.14838), the model first learns to
write the computation, then the written part is removed from the front, stage by stage, until the reply is the
number alone. The written part is the dependency slice of the queried variable: every executed assignment that its
final value depends on (initialisers excluded), in execution order, one `x = value` line each.

  stage s0       all slice lines, then the answer
  stage sK       the first K/(N-1) of the lines removed (N = --stages, default 4)
  stage s{N-1}   the answer only (the same rows as the no-CoT train split)

Every stage holds the same 9,996 programs as `sajuofficial/looptrace-nocot-trace` train, so the final stage is
directly comparable with SFT run 1.

Usage:
  python looptrace/build_stepwise_data.py /tmp/looptrace/data/train.jsonl /tmp/looptrace/stepwise \
      [--push sajuofficial/looptrace-stepwise]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi

QUESTION = re.compile(r"What is the final value of `(\w+)` after this Python code runs\?\n\n```python\n(.*)\n```"
                      r"\n\nReply with the number only\.", re.S)


def dependency_slice(code: str, query: str) -> tuple[list[tuple[str, int]], int]:
    """Run the program line by line; return the (variable, value) of every non-initialiser assignment that the
    final value of `query` depends on, in execution order, and that final value."""
    items: list = []  # (target, expr) or (repeats, [(target, expr), ...])
    for line in code.split("\n"):
        if m := re.fullmatch(r"for _ in range\((\d+)\):", line):
            items.append((int(m.group(1)), []))
        elif m := re.fullmatch(r"( {4})?(\w) = (.+)", line):
            stmt = (m.group(2), m.group(3))
            if m.group(1):
                items[-1][1].append(stmt)
            else:
                items.append(stmt)
        else:
            raise ValueError(f"unparsed line {line!r}")
    env: dict[str, int] = {}
    deps: dict[str, frozenset[int]] = {}
    log: list[tuple[str, int, bool]] = []

    def run(target: str, expr: str) -> None:
        reads = [v for v in re.findall(r"\b[a-z]\b", expr) if v in env]
        step = len(log)
        env[target] = eval(expr, {}, dict(env))  # expressions come from gen_programs, never user input
        deps[target] = frozenset({step}).union(*(deps[r] for r in reads))
        log.append((target, env[target], bool(reads)))

    for it in items:
        if isinstance(it[0], int):
            for _ in range(it[0]):
                for s in it[1]:
                    run(*s)
        else:
            run(*it)
    return [(t, v) for i, (t, v, computed) in enumerate(log) if i in deps[query] and computed], env[query]


def stage_reply(lines: list[str], answer: str, stage: int, stages: int) -> str:
    kept = lines[len(lines) * stage // (stages - 1):]
    return "\n".join([*kept, answer])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train", help="train.jsonl written by build_sft_data.py")
    ap.add_argument("out")
    ap.add_argument("--push", help="private HF dataset repo to upload to")
    ap.add_argument("--stages", type=int, default=4, help="s0 writes every line, the last stage the answer only")
    args = ap.parse_args()
    stages = args.stages
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in Path(args.train).read_text().splitlines()]
    files = {s: (out / f"s{s}.jsonl").open("w") for s in range(stages)}
    lengths: Counter = Counter()
    for r in rows:
        user, answer = r["messages"][0]["content"], r["messages"][1]["content"]
        query, code = QUESTION.fullmatch(user).groups()
        chain, value = dependency_slice(code, query)
        assert str(value) == answer, r["id"]
        assert len(chain) >= r["depth"], (r["id"], len(chain), r["depth"])
        lengths[len(chain)] += 1
        lines = [f"{t} = {v}" for t, v in chain]
        for s, f in files.items():
            reply = stage_reply(lines, answer, s, stages)
            f.write(json.dumps({"messages": [{"role": "user", "content": user},
                                             {"role": "assistant", "content": reply}],
                                "id": r["id"], "depth": r["depth"]}) + "\n")
    for f in files.values():
        f.close()
    assert all(stage_reply([], "7", s, stages) == "7" for s in range(stages))
    print(f"{len(rows)} programs; slice lengths {dict(sorted(lengths.items()))}")
    print("example", rows[0]["id"], *(repr(stage_reply(lines, answer, s, stages)) for s in range(stages)), sep="\n  ")

    if args.push:
        card = "---\nconfigs:\n" + "".join(
            f"- config_name: s{s}\n  data_files:\n  - split: train\n    path: s{s}.jsonl\n" for s in range(stages))
        card += ("---\nStepwise-internalisation curriculum for no-CoT code tracing: the same programs as "
                 "looptrace-nocot-trace train, with the written dependency slice shortened from the front per stage "
                 "(s0 full, s3 answer only). Built by looptrace/build_stepwise_data.py; private working data.\n")
        (out / "README.md").write_text(card)
        api = HfApi()
        api.create_repo(args.push, repo_type="dataset", private=True, exist_ok=True)
        if not api.repo_info(args.push, repo_type="dataset").private:
            raise SystemExit(f"{args.push} exists and is public; refusing to upload")
        api.upload_folder(repo_id=args.push, repo_type="dataset", folder_path=str(out),
                          allow_patterns=["s*.jsonl", "README.md"], commit_message="stepwise curriculum")
        print(f"uploaded to https://huggingface.co/datasets/{args.push} (private)")


if __name__ == "__main__":
    main()

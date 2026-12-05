"""looptrace: a no-CoT code-tracing benchmark for looped language models, in three commands.

  python looptrace/cli.py generate --n 1200 --min-depth 1 --max-depth 12 --seed 7 --out programs.jsonl
  python looptrace/cli.py score -- --adapter sajuofficial/looptrace-sft-frontier:checkpoint-1562 --sets big --passes 1,2,3
  python looptrace/cli.py xray --programs programs.jsonl --log score.log [--tag big/] [--by structure|variables]

`generate` writes fresh programs with a known dependency depth (CPU). `score` runs score_trace.py, which needs a GPU,
torch and transformers, and prints one `ROW {json}` line per program and pass count. `xray` reads those ROW lines
(from score_trace.py or a pass-readout log) and sorts each answer after pass k into correct, stalled, jumped ahead,
another program value, near miss or unrelated, against the value after step k of the program's chain.
"""

from __future__ import annotations

import argparse
import json
import runpy
import sys
from collections import Counter, defaultdict
from pathlib import Path

from chains import dependency_chain, executed, program_values
from gen_programs import MOD, generate

HERE = Path(__file__).parent
KINDS = ("correct", "stalled", "jumped ahead", "another program value", "near miss", "unrelated")
NEAR = 5
MAX_PASS = 5


def classify(got: int, chain: list[int], values: set[int], k: int) -> str:
    """Kind of the answer `got` after pass k of a program whose dependency chain is `chain`."""
    want = chain[k - 1]
    if got == want:
        return KINDS[0]
    if k >= 2 and got == chain[k - 2]:
        return KINDS[1]
    if got in chain[k:]:
        return KINDS[2]
    if got in values:
        return KINDS[3]
    if min((got - want) % MOD, (want - got) % MOD) <= NEAR:
        return KINDS[4]
    return KINDS[5]


def group_of(row: dict, by: str | None) -> str:
    if by == "structure":
        return "loop" if "for _" in row["code"] else "straight"
    if by == "variables":
        return f"{len({target for target, _ in executed(row['code'])})} variables"
    return "all"


def run_generate(args: argparse.Namespace) -> None:
    rows, tries = generate(args.n, args.min_depth, args.max_depth, args.seed, balance_answers=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} programs to {args.out} ({tries} sampled), "
          f"depths {dict(sorted(Counter(r['depth'] for r in rows).items()))}")


def run_score(args: argparse.Namespace) -> None:
    sys.argv = [str(HERE / "score_trace.py"), *args.rest]
    runpy.run_path(str(HERE / "score_trace.py"), run_name="__main__")


def run_xray(args: argparse.Namespace) -> None:
    programs = {r["id"]: r for r in map(json.loads, Path(args.programs).read_text().splitlines())}
    answers: dict[str, dict[int, int]] = defaultdict(dict)
    for line in Path(args.log).read_text(errors="replace").splitlines():
        if line.startswith("ROW ") and (row := json.loads(line[4:]))["tag"].startswith(args.tag) \
                and row["id"] in programs:
            answers[row["id"]][row["passes"]] = int(row["choice"])
    if not answers:
        raise SystemExit(f"no ROW lines with tag {args.tag!r} match a program id in {args.programs}")
    counts: dict[tuple[str, int], Counter] = defaultdict(Counter)
    for pid, by_pass in answers.items():
        prog = programs[pid]
        chain, values = dependency_chain(prog["code"], prog["query"]), program_values(prog["code"])
        for k in range(1, min(len(chain), MAX_PASS) + 1):
            if k in by_pass:
                counts[group_of(prog, args.by), k][classify(by_pass[k], chain, values, k)] += 1
    print(f"{len(answers)} programs; % of answers after pass k, programs with depth >= k")
    print(f"{'group':<14}{'k':>3}{'n':>6}  " + "".join(f"{kind:>24}" for kind in KINDS))
    for (group, k), c in sorted(counts.items()):
        n = sum(c.values())
        print(f"{group:<14}{k:>3}{n:>6}  " + "".join(f"{100 * c[kind] / n:>24.1f}" for kind in KINDS))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate", help="write fresh programs with a known dependency depth")
    g.add_argument("--n", type=int, default=1200)
    g.add_argument("--min-depth", type=int, default=1)
    g.add_argument("--max-depth", type=int, default=12)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--out", required=True)
    s = sub.add_parser("score", help="score a model with score_trace.py (GPU); options after --")
    s.add_argument("rest", nargs=argparse.REMAINDER)
    x = sub.add_parser("xray", help="sort each pass's answer into failure kinds")
    x.add_argument("--programs", required=True, help="jsonl with id, code and query per program")
    x.add_argument("--log", required=True, help="log holding ROW lines")
    x.add_argument("--tag", default="", help="only ROW lines whose tag starts with this")
    x.add_argument("--by", choices=("structure", "variables"), help="split the table by program structure")
    args = ap.parse_args()
    if args.command == "score" and args.rest[:1] == ["--"]:
        args.rest = args.rest[1:]
    {"generate": run_generate, "score": run_score, "xray": run_xray}[args.command](args)


if __name__ == "__main__":
    main()

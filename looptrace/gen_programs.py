"""Generate small Python programs whose output must be traced, with a controllable difficulty dial.

Each program is straight-line code plus optional `for` loops over a few integer variables, all arithmetic mod 100.
The question asks for one variable's final value. The answer comes from actually running the program, so every
label is correct by construction.

Difficulty is measured three ways, recorded on every row:
  depth       longest chain of dependent updates that feeds the queried variable (the "serial" work needed)
  steps       number of assignments executed (loop bodies count once per iteration)
  overwrites  number of times a variable that already had a value is reassigned before the answer

`depth` is the main dial: a model that answers without writing reasoning must do `depth` sequential updates
internally, which is what extra loop passes should help with.

Usage:
  python looptrace/gen_programs.py --n 2000 --min-depth 1 --max-depth 16 --seed 0 --out data/trace_eval.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from dataclasses import dataclass

MOD = 100
VAR_NAMES = list("abcdefghjkmnpqrstuvwxyz")  # no i (loop index), l, o


@dataclass
class Stmt:
    target: str
    expr: str          # python expression, already includes % MOD
    reads: list[str]   # variables the expression reads


def rand_expr(rng: random.Random, live: list[str]) -> tuple[str, list[str]]:
    """A small expression over live variables and constants, reduced mod MOD."""
    kind = rng.choice(["add_const", "add_var", "sub_var", "mul_const", "add_two"])
    c = rng.randint(1, 9)
    if kind == "add_const" or len(live) < 2:
        v = rng.choice(live)
        return f"({v} + {c}) % {MOD}", [v]
    if kind == "mul_const":
        v = rng.choice(live)
        return f"({v} * {rng.randint(2, 3)}) % {MOD}", [v]
    a, b = rng.sample(live, 2)
    if kind == "add_var":
        return f"({a} + {b}) % {MOD}", [a, b]
    if kind == "sub_var":
        return f"({a} - {b}) % {MOD}", [a, b]
    return f"({a} + {b} + {c}) % {MOD}", [a, b]


def build_program(rng: random.Random, n_vars: int, n_stmts: int, loop_prob: float) -> list:
    """Returns a list of items: Stmt or ("for", repeats, [Stmt, ...])."""
    names = rng.sample(VAR_NAMES, n_vars)
    items: list = [Stmt(v, str(rng.randint(0, 20)), []) for v in names]  # initialisers
    for _ in range(n_stmts):
        if rng.random() < loop_prob:
            body = []
            for _ in range(rng.randint(1, 2)):
                expr, reads = rand_expr(rng, names)
                body.append(Stmt(rng.choice(names), expr, reads))
            items.append(("for", rng.randint(2, 4), body))
        else:
            expr, reads = rand_expr(rng, names)
            items.append(Stmt(rng.choice(names), expr, reads))
    return items


def render(items: list) -> str:
    lines = []
    for it in items:
        if isinstance(it, Stmt):
            lines.append(f"{it.target} = {it.expr}")
        else:
            _, reps, body = it
            lines.append(f"for _ in range({reps}):")
            lines.extend(f"    {s.target} = {s.expr}" for s in body)
    return "\n".join(lines)


def trace(items: list) -> tuple[dict, dict, int, int]:
    """Execute while tracking, per variable, the length of the dependency chain behind its current value."""
    env: dict[str, int] = {}
    depth: dict[str, int] = {}
    steps = overwrites = 0

    def run(s: Stmt):
        nonlocal steps, overwrites
        val = eval(s.expr, {}, dict(env))  # expressions are generated above, never user input
        d = 1 + max((depth[r] for r in s.reads), default=-1) if s.reads else 0
        if s.target in env:
            overwrites += 1
        env[s.target], depth[s.target] = val, d
        steps += 1

    for it in items:
        if isinstance(it, Stmt):
            run(it)
        else:
            _, reps, body = it
            for _ in range(reps):
                for s in body:
                    run(s)
    return env, depth, steps, overwrites


def make_row(rng: random.Random, idx: int) -> dict:
    n_vars = rng.randint(2, 5)
    n_stmts = rng.randint(1, 12)
    items = build_program(rng, n_vars, n_stmts, loop_prob=rng.choice([0.0, 0.2, 0.4]))
    env, depth, steps, overwrites = trace(items)
    target = rng.choice(sorted(env))
    code = render(items)
    # cross-check the tracer against real Python execution
    real: dict = {}
    exec(code, {}, real)
    assert real[target] == env[target], (code, target)
    return {
        "id": f"trace-{idx}",
        "code": code,
        "query": target,
        "answer": str(env[target]),
        "depth": depth[target],
        "steps": steps,
        "overwrites": overwrites,
        "n_vars": n_vars,
        "has_loop": any(not isinstance(it, Stmt) for it in items),
    }


def generate(n: int, min_depth: int, max_depth: int, seed: int) -> tuple[list[dict], int]:
    """Rejection-sample `n` unique programs, the same number at every depth (a balanced difficulty curve)."""
    rng = random.Random(seed)
    depths = list(range(min_depth, max_depth + 1))
    per_bin = n // len(depths)
    bins: dict[int, list] = {d: [] for d in depths}
    seen_code: set[str] = set()
    tries = 0
    while any(len(v) < per_bin for v in bins.values()):
        tries += 1
        if tries > 5_000_000:
            raise SystemExit(f"could not fill bins: { {d: len(v) for d, v in bins.items()} }")
        row = make_row(rng, tries)
        if row["depth"] in bins and len(bins[row["depth"]]) < per_bin and row["code"] not in seen_code:
            seen_code.add(row["code"])
            bins[row["depth"]].append(row)
    rows = [r for d in depths for r in bins[d]]
    rng.shuffle(rows)
    return rows, tries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="rows to write")
    ap.add_argument("--min-depth", type=int, default=1)
    ap.add_argument("--max-depth", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows, tries = generate(args.n, args.min_depth, args.max_depth, args.seed)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows to {args.out} ({tries} programs sampled)")
    print("rows per depth:", dict(sorted(Counter(r["depth"] for r in rows).items())))
    print("answer distribution (top 5):", Counter(r["answer"] for r in rows).most_common(5))


if __name__ == "__main__":
    main()

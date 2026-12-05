"""Trace looptrace's generated programs in plain Python: the dependency chain behind a variable, and every value computed.

Torch-free, so the command-line tool and the training wrappers share it. Programs come from gen_programs.py; the
expressions are evaluated with eval, so never pass code from anywhere else.
"""

from __future__ import annotations

import re


def parse_program(code: str) -> list:
    """Top-level items of a generated program: (target, expr) pairs and (repeats, [(target, expr), ...]) loops."""
    items: list = []
    for line in code.split("\n"):
        if m := re.fullmatch(r"for _ in range\((\d+)\):", line):
            items.append((int(m.group(1)), []))
        elif m := re.fullmatch(r"( {4})?(\w) = (.+)", line):
            (items[-1][1] if m.group(1) else items).append((m.group(2), m.group(3)))
        else:
            raise ValueError(f"unparsed line {line!r}")
    return items


def executed(code: str) -> list[tuple[str, str]]:
    """Every assignment in execution order, loops unrolled."""
    out: list[tuple[str, str]] = []
    for it in parse_program(code):
        out += it[1] * it[0] if isinstance(it[0], int) else [it]
    return out


def dependency_chain(code: str, query: str) -> list[int]:
    """Values along the longest chain of updates behind `query`'s final value, first step first (len == depth)."""
    env: dict[str, int] = {}
    chain: dict[str, list[int]] = {}
    for target, expr in executed(code):
        reads = [v for v in re.findall(r"\b[a-z]\b", expr) if v in env]
        env[target] = eval(expr, {}, dict(env))  # expressions come from gen_programs, never user input
        longest = max((chain[r] for r in reads), key=len, default=None) if reads else None
        chain[target] = [] if longest is None else [*longest, env[target]]
    return chain[query]


def program_values(code: str) -> set[int]:
    """Every value any assignment of the program computes."""
    env: dict[str, int] = {}
    seen: set[int] = set()
    for target, expr in executed(code):
        env[target] = eval(expr, {}, dict(env))
        seen.add(env[target])
    return seen

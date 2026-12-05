"""Run Halo's SFT script with each training forward's loop pass count set by its program's depth.

Every training forward must hold one program (packing off, batch size 1). The outer model's forward keeps the token
ids, since the text model receives only embeddings; the wrapper decodes them, parses the
program and the asked variable, computes the depth (the longest chain of updates behind the variable, as
gen_programs.py defines it) and runs the forward at min(depth + PASS_OFFSET, PASS_CAP) passes, so a deep program can
only be answered by using more passes. Eval forwards keep the configured count. It raises on a forward it cannot parse.

Usage (inside the Halo image, from the Halo source root):
  python sft_depth_passes.py scripts/training/sft.py <config.yaml>
"""

from __future__ import annotations

import functools
import os
import re
import runpy
import sys
from collections import Counter

from transformers import AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopModel, Inkling2LoopTextModel

MODEL_ID = "thinkingmachines/TML-d24-varloop-research"
PASS_OFFSET = int(os.environ.get("PASS_OFFSET", "1"))
PASS_CAP = int(os.environ.get("PASS_CAP", "8"))
QUESTION = re.compile(r"final value of `(\w+)` after this Python code runs\?\n\n```python\n(.*?)\n```", re.S)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
draws: Counter = Counter()
upstream_forward = Inkling2LoopTextModel.forward
upstream_outer_forward = Inkling2LoopModel.forward
current_ids: list = [None]  # token ids of the forward in flight: the text model only receives embeddings


def program_depth(code: str, query: str) -> int:
    items: list = []
    for line in code.split("\n"):
        if m := re.fullmatch(r"for _ in range\((\d+)\):", line):
            items.append((int(m.group(1)), []))
        elif m := re.fullmatch(r"( {4})?(\w) = (.+)", line):
            (items[-1][1] if m.group(1) else items).append((m.group(2), m.group(3)))
        else:
            raise ValueError(f"unparsed line {line!r}")
    depth: dict[str, int] = {}

    def run(target: str, expr: str) -> None:
        reads = [v for v in re.findall(r"\b[a-z]\b", expr) if v in depth]
        depth[target] = 1 + max(depth[r] for r in reads) if reads else 0

    for it in items:
        if isinstance(it[0], int):
            for _ in range(it[0]):
                for s in it[1]:
                    run(*s)
        else:
            run(*it)
    return depth[query]


@functools.wraps(upstream_outer_forward)
def outer_forward_keeping_ids(self, *args, **kwargs):
    current_ids[0] = kwargs.get("input_ids", args[0] if args else None)
    try:
        return upstream_outer_forward(self, *args, **kwargs)
    finally:
        current_ids[0] = None


@functools.wraps(upstream_forward)
def forward_with_depth_passes(self, *args, **kwargs):
    if not self.training:
        return upstream_forward(self, *args, **kwargs)
    ids = current_ids[0]
    if ids is None or ids.shape[0] != 1:
        raise SystemExit(f"depth-matched passes need one program per forward (packing false, batch size 1); the "
                         f"forward held input_ids of shape {None if ids is None else tuple(ids.shape)}")
    found = QUESTION.findall(tokenizer.decode(ids[0]))
    if len(found) != 1:
        raise SystemExit(f"expected one program per forward, found {len(found)}")
    query, code = found[0]
    passes = min(program_depth(code, query) + PASS_OFFSET, PASS_CAP)
    draws[passes] += 1
    n = sum(draws.values())
    if n <= 8 or n % 500 == 0:
        print(f"depth passes: forward {n} ran {passes} passes; histogram {dict(sorted(draws.items()))}", flush=True)
    configured = self.config.loop_num_passes
    self.config.loop_num_passes = passes
    try:
        return upstream_forward(self, *args, **kwargs)
    finally:
        self.config.loop_num_passes = configured


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    Inkling2LoopModel.forward = outer_forward_keeping_ids
    Inkling2LoopTextModel.forward = forward_with_depth_passes
    script, sys.argv = sys.argv[1], sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
    if not draws:
        raise SystemExit("no training forward went through the depth-pass wrapper")
    print(f"depth passes: final histogram {dict(sorted(draws.items()))}", flush=True)


if __name__ == "__main__":
    main()

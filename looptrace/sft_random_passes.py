"""Run Halo's SFT script with a random loop pass count ($PASS_CHOICES, default 1-5; `5` alone fixes it) for every training forward of Inkling-2-Mini.

Inkling2LoopTextModel.forward reads `config.loop_num_passes` once, when it sets up the loop; nothing else in a
training forward reads it, and checkpointed layers recompute from saved inputs, so a backward always matches its
forward. The wrapper sets a uniform draw before each training forward and restores the configured count after it;
eval forwards keep the configured count. It prints the first draws and a running histogram so the log proves the
draws took effect.

Usage (inside the Halo image, from the Halo source root):
  python sft_random_passes.py scripts/training/sft.py <config.yaml>
"""

from __future__ import annotations

import functools
import os
import random
import runpy
import sys
from collections import Counter

from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopTextModel

PASS_CHOICES = tuple(int(c) for c in os.environ.get("PASS_CHOICES", "1,2,3,4,5").split(","))
SEED = 0

rng = random.Random(SEED)
draws: Counter = Counter()
upstream_forward = Inkling2LoopTextModel.forward


@functools.wraps(upstream_forward)
def forward_with_random_passes(self, *args, **kwargs):
    if not self.training:
        return upstream_forward(self, *args, **kwargs)
    configured = self.config.loop_num_passes
    passes = rng.choice(PASS_CHOICES)
    draws[passes] += 1
    n = sum(draws.values())
    if n <= 8 or n % 200 == 0:
        print(f"random passes: forward {n} ran {passes} passes; histogram {dict(sorted(draws.items()))}", flush=True)
    self.config.loop_num_passes = passes
    try:
        return upstream_forward(self, *args, **kwargs)
    finally:
        self.config.loop_num_passes = configured


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    Inkling2LoopTextModel.forward = forward_with_random_passes
    script, sys.argv = sys.argv[1], sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
    if not draws:
        raise SystemExit("no training forward went through the random-pass wrapper; the run trained at a fixed count")
    print(f"random passes: final histogram {dict(sorted(draws.items()))}", flush=True)


if __name__ == "__main__":
    main()

"""Run Halo's SFT script with its fresh LoRA adapter initialised from an earlier run's saved adapter.

Halo's SFT builds a new adapter from `peft_config` and has no option to start it from saved weights (resume restores
a run's own checkpoint, not another run's). The wrapper patches `PeftModel.__init__` so that the first adapter built
loads the weights in $WARM_START_ADAPTER: a local directory or `repo[:subfolder]` holding adapter_model.safetensors,
or a directory whose newest `checkpoint-N` subdirectory does. It raises unless every adapter tensor of the live model
is loaded and every saved tensor finds a home. The optimizer and LR schedule start fresh. With
WARM_START_NEW_MODULES_TO_SAVE set, full-trained module copies the saved adapter lacks are allowed: they start from
the base weights.

Usage (inside the Halo image, from the Halo source root):
  WARM_START_ADAPTER=/tmp/out/stage0 python sft_warm_start.py scripts/training/sft.py <config.yaml>
"""

from __future__ import annotations

import functools
import os
import re
import runpy
import sys
from pathlib import Path

from peft import PeftModel
from peft.utils import get_peft_model_state_dict, load_peft_weights, set_peft_model_state_dict

upstream_init = PeftModel.__init__
loaded: list[str] = []


def find_adapter(spec: str) -> tuple[str, str | None]:
    path = Path(spec)
    if path.is_dir():
        if (path / "adapter_model.safetensors").is_file():
            return str(path), None
        ckpts = sorted(path.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        if not ckpts:
            raise SystemExit(f"{spec} holds no adapter_model.safetensors and no checkpoint-N directory")
        return str(ckpts[-1]), None
    repo, _, sub = spec.partition(":")
    return repo, sub or None


@functools.wraps(upstream_init)
def init_with_warm_start(self, *args, **kwargs):
    upstream_init(self, *args, **kwargs)
    if loaded:
        return
    source, sub = find_adapter(os.environ["WARM_START_ADAPTER"])
    weights = load_peft_weights(source, **({"subfolder": sub} if sub else {}))
    if os.environ.get("WARM_START_NEW_MODULES_TO_SAVE"):  # copies the saved adapter lacks keep the base weights
        weights = {**get_peft_model_state_dict(self), **weights}
    result = set_peft_model_state_dict(self, weights)
    pattern = r"lora_" if os.environ.get("WARM_START_NEW_MODULES_TO_SAVE") else r"lora_|modules_to_save"
    missing = [k for k in result.missing_keys if re.search(pattern, k)]  # the flag: full copies start from base
    if missing or result.unexpected_keys:
        raise SystemExit(f"warm start from {source}: {len(missing)} adapter tensors not loaded (e.g. {missing[:2]}), "
                         f"{len(result.unexpected_keys)} saved tensors unused (e.g. {result.unexpected_keys[:2]})")
    loaded.append(source)
    print(f"warm start: loaded {len(weights)} adapter tensors from {source}" + (f":{sub}" if sub else ""), flush=True)


def main():
    if len(sys.argv) < 2 or "WARM_START_ADAPTER" not in os.environ:
        raise SystemExit(__doc__)
    PeftModel.__init__ = init_with_warm_start
    script, sys.argv = sys.argv[1], sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
    if not loaded:
        raise SystemExit("no PeftModel was built, so the run did not start from the warm-start adapter")


if __name__ == "__main__":
    main()

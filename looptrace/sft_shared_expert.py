"""Run Halo's SFT script with a dense shared expert grafted into every looped layer of Inkling-2-Mini's MoE.

The looped model has 128 routed experts per layer and no shared expert, and the experts are frozen under LoRA on one
GPU. This wrapper adds a SwiGLU MLP of width SHARED_EXPERT_DIM beside the MoE in each loop layer
(loop_layer_index_start..end): the layer's MoE returns experts(h) + shared_expert(h). Halo swaps the stock MoE block
for its own MoE layer, so the graft wraps the forward of whichever MLP module each loop layer holds. The output projection starts at zero,
so the grafted model computes exactly what the base does at step 0. The graft is trained in full, at
SHARED_EXPERT_LR_SCALE times the LoRA learning rate. It is not saved: this wrapper is for short checks of step accuracy.

Usage (inside the Halo image, from the Halo source root; chain it after the other wrappers):
  SHARED_EXPERT_DIM=512 python sft_shared_expert.py scripts/training/sft.py <config.yaml>
"""

from __future__ import annotations

import functools
import os
import runpy
import sys

import torch
import torch.nn.functional as F
from peft import PeftModel
from torch import nn
from transformers.models.inkling2_loop import modeling_inkling2_loop as inkling

from halo.trainers.sft import DistributedSFTTrainer

SHARED_EXPERT_DIM = int(os.environ.get("SHARED_EXPERT_DIM", "512"))
SHARED_EXPERT_LR_SCALE = float(os.environ.get("SHARED_EXPERT_LR_SCALE", "1"))
upstream_peft_init = PeftModel.__init__
upstream_create_optimizer = DistributedSFTTrainer.create_optimizer
grafted: list[int] = []


class SharedExpert(nn.Module):
    """Dense SwiGLU MLP; zero output projection, so it adds nothing until trained."""

    def __init__(self, hidden: int, width: int):
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden, 2 * width, bias=False)
        self.down_proj = nn.Linear(width, hidden, bias=False)
        nn.init.zeros_(self.down_proj.weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(hidden_states).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


def graft_forward(mlp: nn.Module) -> None:
    """Make `mlp` return its own output plus its shared expert's (the first element when it returns a tuple)."""
    upstream = mlp.forward

    @functools.wraps(upstream)
    def forward(hidden_states, *args, **kwargs):
        out = upstream(hidden_states, *args, **kwargs)
        extra = mlp.shared_expert(hidden_states).to(hidden_states.dtype)
        return (out[0] + extra, *out[1:]) if isinstance(out, tuple) else out + extra

    mlp.forward = forward


@functools.wraps(upstream_peft_init)
def peft_init(self, *args, **kwargs):
    upstream_peft_init(self, *args, **kwargs)
    if grafted:
        return
    text = next(m for m in self.modules() if isinstance(m, inkling.Inkling2LoopTextModel))
    start, end = text.config.loop_layer_index_start, text.config.loop_layer_index_end
    for idx in range(start, end):
        mlp = text.layers[idx].mlp
        device = next(p.device for p in mlp.parameters())
        mlp.shared_expert = SharedExpert(text.config.hidden_size, SHARED_EXPERT_DIM).to(device, torch.bfloat16)
        graft_forward(mlp)
        grafted.append(idx)
    count = sum(p.numel() for i in grafted for p in text.layers[i].mlp.shared_expert.parameters())
    print(f"shared expert: grafted width {SHARED_EXPERT_DIM} into loop layers {start}-{end - 1} "
          f"({type(text.layers[start].mlp).__name__}), {count:,} parameters",
          flush=True)


@functools.wraps(upstream_create_optimizer)
def create_optimizer(self, model=None):
    fresh = self.optimizer is None
    optimizer = upstream_create_optimizer(self, model)
    if not fresh:
        return optimizer
    names = {id(p): n for n, p in self.model.named_parameters()}
    found = 0
    for group in list(optimizer.param_groups):
        is_graft = ["shared_expert" in names.get(id(p), "") for p in group["params"]]
        if not any(is_graft):
            continue
        listed = [k for k in ("params", "param_names") if k in group]  # AdamWBF16 keeps names beside the params
        split = {k: ([v for v, g in zip(group[k], is_graft, strict=True) if g],
                     [v for v, g in zip(group[k], is_graft, strict=True) if not g]) for k in listed}
        for k in listed:
            group[k] = split[k][1]
        optimizer.add_param_group({**{k: v for k, v in group.items() if k not in listed},
                                   **{k: split[k][0] for k in listed}, "lr": group["lr"] * SHARED_EXPERT_LR_SCALE})
        found += sum(p.numel() for p in split["params"][0])
    optimizer.param_groups[:] = [g for g in optimizer.param_groups if g["params"]]
    if not found:
        raise SystemExit("the grafted shared experts are not in the optimizer: something froze them after the graft")
    print(f"shared expert: {found:,} parameters in the optimizer at {SHARED_EXPERT_LR_SCALE} x the learning rate",
          flush=True)
    return optimizer


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    PeftModel.__init__ = peft_init
    DistributedSFTTrainer.create_optimizer = create_optimizer
    script, sys.argv = sys.argv[1], sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
    if not grafted:
        raise SystemExit("no PeftModel was built, so nothing was grafted")


if __name__ == "__main__":
    main()

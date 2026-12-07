"""Carry gate: let each loop pass start from the previous pass's output instead of restarting from the pre-loop state.

Upstream, every pass after the first starts from the pre-loop hidden state and sees the previous pass only through
the message channel. With the gate, pass k + 1 starts from pre + tanh(w) * (h_k - pre), w a per-channel vector of the
hidden size initialised at zero, so the model is unchanged until training opens the gate. `install()` adds the module
as `carry_gate` on every Inkling2LoopTextModel built afterwards; list `carry_gate` in lora_modules_to_save to train and
save it with the adapter.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers.models.inkling2_loop import modeling_inkling2_loop as inkling


class CarryGate(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, pre: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        return pre + torch.tanh(self.weight).to(pre.dtype) * (previous - pre)


def install() -> None:
    upstream_init = inkling.Inkling2LoopTextModel.__init__
    if getattr(upstream_init, "carry_installed", False):
        return

    def init(self, config, *args, **kwargs):
        upstream_init(self, config, *args, **kwargs)
        self.carry_gate = CarryGate(config.hidden_size)

    init.carry_installed = True
    inkling.Inkling2LoopTextModel.__init__ = init


def start(text, pre: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
    """The hidden state a pass after the first starts from: `pre` when no gate is installed."""
    gate = getattr(text, "carry_gate", None)
    return pre if gate is None else gate(pre, previous)


def zero_(text) -> None:
    """Set every copy of the gate (the base module and PEFT's trained copy) to zero: closed, the upstream model."""
    with torch.no_grad():
        for p in text.carry_gate.parameters():
            p.zero_()


def stats(text) -> tuple[float, float]:
    """Mean and max |tanh(w)| of the gate copy in use."""
    gate = text.carry_gate
    copies = getattr(gate, "modules_to_save", None)  # PEFT's wrapper: the trained copy, one adapter here
    if copies:
        gate = next(iter(copies.values()))
    g = torch.tanh(gate.weight.detach().float()).abs()
    return g.mean().item(), g.max().item()

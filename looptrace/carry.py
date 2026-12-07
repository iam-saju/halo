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
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.models.inkling2_loop import modeling_inkling2_loop as inkling

upstream_forward = inkling.Inkling2LoopTextModel.forward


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


def gated_forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                  use_cache=None, use_gate=True, **kwargs):
    """The text model's loop forward with the carry gate, for scoring (no cache). use_gate=False is upstream."""
    for flag in ("output_hidden_states", "output_attentions", "return_dict", "output_router_logits"):
        kwargs.pop(flag, None)
    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)
    if position_ids is None:
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
    mk = {"config": self.config, "inputs_embeds": inputs_embeds, "attention_mask": attention_mask, "cache": None,
          "position_ids": position_ids}
    masks = {"full_attention": create_causal_mask(**mk), "sliding_attention": create_sliding_window_causal_mask(**mk),
             "linear_attention": create_recurrent_attention_mask(**mk)}
    dist = {"full_attention": inkling.get_relative_distance(inputs_embeds, None, is_sliding=False),
            "sliding_attention": inkling.get_relative_distance(inputs_embeds, None, is_sliding=True)}
    common = {"cache": None, "position_ids": position_ids, **kwargs}

    def run(layers, h, b, carried=None):
        for idx, layer in enumerate(layers):
            extra = () if carried is None else (self.message_input(carried[1], carried[0], idx),)
            new = layer(h, b, *extra, attention_mask=masks[layer.attention_type],
                        relative_distance=dist[layer.attention_type], conv_mask=masks["linear_attention"], **common)
            if layer.is_block_boundary:
                b = torch.cat([b, h.unsqueeze(-2)], dim=-2)
            h = new
        return h, b

    start_idx, end_idx = self.config.loop_layer_index_start, self.config.loop_layer_index_end
    loop = self.layers[start_idx:end_idx]
    empty = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
    pre_h, pre_b = run(self.layers[:start_idx], inputs_embeds, empty)
    n_pre = pre_b.shape[-2]
    h, b = run(loop, pre_h, pre_b)
    for _ in range(1, self.config.loop_num_passes):
        carried = (h, b[..., n_pre + 1 :, :])
        h0 = start(self, pre_h, h) if use_gate else pre_h
        h, b = run(loop, h0, pre_b, carried)
    h, b = run(self.layers[end_idx:], h, b)
    h = self.norm(self.final_input(b, h)[0]).to(inputs_embeds.dtype)
    return MoeModelOutputWithPast(last_hidden_state=h, cache=None)

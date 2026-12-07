"""Run Halo's SFT script with pass-aligned step supervision on Inkling-2-Mini's loop.

Each training forward holds one program (packing off, batch size 1). It runs at depth + 1 loop passes (capped at
PASS_CAP), as sft_depth_passes.py does. In addition, after loop pass k (k = 1..depth) the post-loop layers, the
final norm and the LM head read that pass's state, and a cross-entropy term asks the answer position to predict the
value after step k of the asked variable's dependency chain. The loop then has to hold one more step per pass,
which is what extra passes would need to buy extra depth. The per-pass terms are averaged and added to the SFT loss
with weight STEP_LOSS_WEIGHT, scaled like the SFT loss. Eval forwards run upstream code at the configured count.

v2 switches (all off by default, which reproduces v1):
  OVER_PASSES=n       run 0..n extra passes past depth + 1 (drawn per program); each pass after the last chain step
                      but before the final one is read out too, with the final answer as target (a hold loss).
  MESSAGE_NOISE=s     add Gaussian noise of std s to the inter-pass messages in training (they are averages of
                      RMS-normalised states, so s is relative to a unit scale).
  CHANNEL_LR_SCALE=f  give trainable parameters whose name holds "message" or "carry_gate" (the message gates,
                      message_input and the carry gate, trained as full copies via lora_modules_to_save) f times the
                      learning rate of the LoRA weights.
  GROUP_CLIP=a,b      clip the LoRA gradients to norm a and the channel gradients to norm b, separately, so a channel
                      spike cannot shrink the LoRA step (set max_grad_norm: 0 to turn the global clip off).
  DETACH_EVERY=n      cut the gradient through the inter-pass message before every n-th pass (truncated
                      backpropagation through the passes); each pass still gets its own step loss.
  CARRY_GATE=1        install carry.py's gate: each pass starts from a gated mix of the pre-loop state and the
                      previous pass's output (closed at the start; list carry_gate in lora_modules_to_save).
  CARRY_GATE_KEEP=1   keep the gate the warm-start adapter holds instead of closing it before the first step.

The text model's forward is replaced by a copy of transformers 5.24's Inkling2LoopTextModel.forward with the
per-pass readout added; outside training it calls the upstream forward unchanged.

Usage (inside the Halo image, from the Halo source root):
  python sft_pass_supervision.py scripts/training/sft.py <config.yaml>
"""

from __future__ import annotations

import functools
import os
import random
import re
import runpy
import sys
import types
from collections import Counter

import torch
import carry
import torch.nn.functional as F
from chains import dependency_chain
from transformers import AutoTokenizer
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.models.inkling2_loop import modeling_inkling2_loop as inkling

from halo.trainers.sft import DistributedSFTTrainer

MODEL_ID = "thinkingmachines/TML-d24-varloop-research"
PASS_OFFSET = int(os.environ.get("PASS_OFFSET", "1"))
PASS_CAP = int(os.environ.get("PASS_CAP", "8"))
STEP_LOSS_WEIGHT = float(os.environ.get("STEP_LOSS_WEIGHT", "1.0"))
OVER_PASSES = int(os.environ.get("OVER_PASSES", "0"))
MESSAGE_NOISE = float(os.environ.get("MESSAGE_NOISE", "0"))
CHANNEL_LR_SCALE = float(os.environ.get("CHANNEL_LR_SCALE", "1"))
GROUP_CLIP = tuple(float(v) for v in os.environ["GROUP_CLIP"].split(",")) if os.environ.get("GROUP_CLIP") else None
DETACH_EVERY = int(os.environ.get("DETACH_EVERY", "0"))
CARRY_GATE = bool(os.environ.get("CARRY_GATE"))
CARRY_GATE_KEEP = bool(os.environ.get("CARRY_GATE_KEEP"))
QUESTION = re.compile(r"final value of `(\w+)` after this Python code runs\?\n\n```python\n(.*?)\n```", re.S)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
TEXT_ID = tokenizer.convert_tokens_to_ids("<|content_text|>")
VALUE_IDS = [tokenizer(str(v), add_special_tokens=False)["input_ids"] for v in range(100)]
assert all(len(v) == 1 for v in VALUE_IDS)
state: dict = {"ids": None, "head": None, "step_losses": [], "step_hits": []}
stats: Counter = Counter()
window: Counter = Counter()  # step-loss tally since the last progress line
upstream_text_forward = inkling.Inkling2LoopTextModel.forward
upstream_compute_loss = DistributedSFTTrainer.compute_loss
upstream_create_optimizer = DistributedSFTTrainer.create_optimizer


def run_layers(layers, hidden_states, block_states, masks, distances, **layer_kwargs):
    for layer in layers:
        new = layer(hidden_states, block_states, attention_mask=masks[layer.attention_type],
                    relative_distance=distances[layer.attention_type], conv_mask=masks["linear_attention"],
                    **layer_kwargs)
        if layer.is_block_boundary:
            block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
        hidden_states = new
    return hidden_states, block_states


def supervised_forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                       use_cache=None, **kwargs):
    """Upstream forward plus the per-pass readout; training only, so no cache."""
    for flag in ("output_hidden_states", "output_attentions", "return_dict", "output_router_logits"):
        kwargs.pop(flag, None)
    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)
    if position_ids is None:
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
    mask_kwargs = {"config": self.config, "inputs_embeds": inputs_embeds, "attention_mask": attention_mask,
                   "cache": None, "position_ids": position_ids}
    masks = {"full_attention": create_causal_mask(**mask_kwargs),
             "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
             "linear_attention": create_recurrent_attention_mask(**mask_kwargs)}
    distances = {"full_attention": inkling.get_relative_distance(inputs_embeds, None, is_sliding=False),
                 "sliding_attention": inkling.get_relative_distance(inputs_embeds, None, is_sliding=True)}
    common = {"cache": None, "position_ids": position_ids, **kwargs}

    ids = state["ids"]
    query, code = QUESTION.findall(tokenizer.decode(ids[0]))[0]
    chain = dependency_chain(code, query)
    extra = random.randint(0, OVER_PASSES) if OVER_PASSES else 0
    passes = min(len(chain) + PASS_OFFSET + extra, PASS_CAP)
    state["passes"] = passes
    stats[f"passes={passes}"] += 1
    stats[f"extra={min(extra, max(passes - len(chain) - PASS_OFFSET, 0))}"] += 1
    answer_pos = int((ids[0] == TEXT_ID).nonzero()[-1])  # the assistant turn's <|content_text|> predicts the number
    supervise = len(chain) < passes  # every chain step has a pass of its own before the last

    start, end = self.config.loop_layer_index_start, self.config.loop_layer_index_end
    loop_layers, post_layers = self.layers[start:end], self.layers[end:]
    hidden_states = inputs_embeds
    block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
    hidden_states, block_states = run_layers(self.layers[:start], hidden_states, block_states, masks, distances,
                                             **common)
    pre_hidden, pre_blocks = hidden_states, block_states
    num_pre_blocks = pre_blocks.shape[-2]

    def read_out(step: int, hidden, blocks) -> None:
        h, b = run_layers(post_layers, hidden, blocks, masks, distances, **common)
        h = self.norm(self.final_input(b, h)[0]).to(inputs_embeds.dtype)
        lm_head, softcap = state["head"]
        logits = softcap(lm_head(h[:, answer_pos]).float())
        target = torch.tensor([VALUE_IDS[chain[step]][0]], device=logits.device)
        state["step_losses"].append(F.cross_entropy(logits, target))
        state["step_hits"].append(int(logits.argmax(-1).item() == target.item()))

    hidden_states, block_states = run_layers(loop_layers, hidden_states, block_states, masks, distances, **common)
    if supervise:
        read_out(0, hidden_states, block_states)
    for loop_idx in range(1, passes):
        previous_blocks = block_states[..., num_pre_blocks + 1 :, :]
        previous_hidden = hidden_states
        if DETACH_EVERY and loop_idx % DETACH_EVERY == 0:
            previous_blocks, previous_hidden = previous_blocks.detach(), previous_hidden.detach()
        hidden_states, block_states = carry.start(self, pre_hidden, previous_hidden), pre_blocks
        for loop_layer_idx, layer in enumerate(loop_layers):
            messages = self.message_input(previous_blocks, previous_hidden, loop_layer_idx)
            if MESSAGE_NOISE:
                messages = messages + MESSAGE_NOISE * torch.randn_like(messages)
            new = layer(hidden_states, block_states, messages, attention_mask=masks[layer.attention_type],
                        relative_distance=distances[layer.attention_type], conv_mask=masks["linear_attention"],
                        **common)
            if layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)],
                                         dim=-2)
            hidden_states = new
        if supervise and loop_idx < passes - 1:  # v1: loop_idx < len(chain) == passes - 1 when no extra passes
            read_out(min(loop_idx, len(chain) - 1), hidden_states, block_states)

    hidden_states, block_states = run_layers(post_layers, hidden_states, block_states, masks, distances, **common)
    hidden_states = self.final_input(block_states, hidden_states)[0]
    hidden_states = self.norm(hidden_states).to(inputs_embeds.dtype)
    return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=None)


@functools.wraps(upstream_text_forward)
def text_forward(self, *args, **kwargs):
    if not self.training or state["ids"] is None:
        return upstream_text_forward(self, *args, **kwargs)
    out = supervised_forward(self, *args, **kwargs)
    if os.environ.get("CHECK_EQUIVALENCE") and not stats["equivalence_checked"]:
        stats["equivalence_checked"] = 1
        configured = self.config.loop_num_passes
        self.config.loop_num_passes = state["passes"]
        try:
            with torch.no_grad():
                ref = upstream_text_forward(self, *args, **kwargs).last_hidden_state
        finally:
            self.config.loop_num_passes = configured
        diff = (out.last_hidden_state.detach().float() - ref.float()).abs().max().item()
        print(f"pass supervision: equivalence with the upstream forward at {state['passes']} passes, max abs "
              f"difference {diff:.3e} (hidden scale {ref.float().abs().max().item():.3e})", flush=True)
    return out


@functools.wraps(upstream_compute_loss)
def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
    training = model.training
    state["step_losses"], state["step_hits"] = [], []
    if training:
        ids = inputs["input_ids"]
        if ids.shape[0] != 1:
            raise SystemExit(f"pass supervision needs one program per forward (packing false, batch size 1); got "
                             f"input_ids of shape {tuple(ids.shape)}")
        if state["head"] is None:
            head = next(m for m in model.modules() if isinstance(m, inkling.Inkling2LoopForConditionalGeneration))
            state["head"] = (head.lm_head, head.logit_softcap)
            if CARRY_GATE:
                text = next(m for m in model.modules() if isinstance(m, inkling.Inkling2LoopTextModel))
                if not CARRY_GATE_KEEP:
                    carry.zero_(text)  # loading may leave the new module uninitialised; start closed, as upstream
                state["text"] = text
                print(f"carry: gate {'kept from the warm start' if CARRY_GATE_KEEP else 'closed'} before the first "
                      f"step, |g| mean/max {carry.stats(text)}", flush=True)
        state["ids"] = ids
    try:
        result = upstream_compute_loss(self, model, inputs, return_outputs=return_outputs,
                                       num_items_in_batch=num_items_in_batch)
    finally:
        state["ids"] = None
    if not (training and state["step_losses"]):
        return result
    step_loss = torch.stack(state["step_losses"]).mean()
    scale = 1.0
    if num_items_in_batch is not None:  # the SFT loss is this micro-batch's token sum over the step's token count
        scale = float((inputs["labels"] != -100).sum()) / float(num_items_in_batch)
    stats["forwards"] += 1
    if CARRY_GATE and stats["forwards"] % 80 == 0:  # every 10 optimizer steps at 8 accumulation steps
        mean, top = carry.stats(state["text"])
        print(f"carry: forward {stats['forwards']}, |g| mean {mean:.4f} max {top:.4f}", flush=True)
    window["loss"] += float(step_loss)
    window["hits"] += sum(state["step_hits"])
    window["terms"] += len(state["step_hits"])
    window["forwards"] += 1
    if stats["forwards"] <= 4 or stats["forwards"] % 200 == 0:
        print(f"pass supervision: forward {stats['forwards']}, last {window['forwards']} forwards: mean step loss "
              f"{window['loss'] / window['forwards']:.3f}, step accuracy {window['hits'] / window['terms']:.3f} over "
              f"{window['terms']} steps; {dict(sorted(stats.items()))}", flush=True)
        window.clear()
    if return_outputs:
        loss, outputs = result
        return loss + STEP_LOSS_WEIGHT * scale * step_loss, outputs
    return result + STEP_LOSS_WEIGHT * scale * step_loss


def report_gradient(name: str, grad: torch.Tensor) -> None:
    """Print the first gradient a channel parameter receives, to show the full copies train."""
    if not stats[f"grad_seen:{name}"]:
        stats[f"grad_seen:{name}"] = 1
        print(f"pass supervision: gradient on {name}, norm {grad.float().norm().item():.3e}", flush=True)


def install_group_clip(optimizer) -> None:
    """Clip LoRA and channel gradients to their own norms (GROUP_CLIP) right before every optimizer step."""
    lora_max, channel_max = GROUP_CLIP
    upstream_step = optimizer.step

    def step(opt, *args, **kwargs):
        norms = {}
        for kind, limit in (("lora", lora_max), ("channel", channel_max)):
            grads = [p for g in optimizer.param_groups if bool(g.get("channel")) == (kind == "channel")
                     for p in g["params"] if p.grad is not None]
            if grads:
                norms[kind] = float(torch.nn.utils.clip_grad_norm_(grads, limit))
        stats["optimizer_steps"] += 1
        if stats["optimizer_steps"] <= 8 or stats["optimizer_steps"] % 25 == 0:
            print(f"pass supervision: optimizer step {stats['optimizer_steps']}, gradient norms before clipping "
                  + ", ".join(f"{k} {v:.3g}" for k, v in norms.items()), flush=True)
        return upstream_step(*args, **kwargs)

    optimizer.step = types.MethodType(step, optimizer)  # a bound method, as the LR scheduler's step hook needs


@functools.wraps(upstream_create_optimizer)
def create_optimizer(self, model=None):
    fresh = self.optimizer is None
    optimizer = upstream_create_optimizer(self, model)
    if not fresh or CHANNEL_LR_SCALE == 1:
        return optimizer
    names = {id(p): n for n, p in self.model.named_parameters()}
    moved = 0
    for group in list(optimizer.param_groups):
        is_channel = [any(t in names.get(id(p), "") for t in ("message", "carry_gate")) for p in group["params"]]
        if not any(is_channel):
            continue
        listed = [k for k in ("params", "param_names") if k in group]  # AdamWBF16 keeps names beside the params
        split = {k: ([v for v, c in zip(group[k], is_channel, strict=True) if c],
                     [v for v, c in zip(group[k], is_channel, strict=True) if not c]) for k in listed}
        for k in listed:
            group[k] = split[k][1]
        optimizer.add_param_group({**{k: v for k, v in group.items() if k not in listed},
                                   **{k: split[k][0] for k in listed}, "lr": group["lr"] * CHANNEL_LR_SCALE,
                                   "channel": True})
        moved += sum(p.numel() for p in split["params"][0])
    optimizer.param_groups[:] = [g for g in optimizer.param_groups if g["params"]]
    if not moved:
        raise SystemExit("CHANNEL_LR_SCALE is set but no trainable parameter name holds 'message' or 'carry_gate'")
    channel_group = optimizer.param_groups[-1]["params"]
    for p in {id(q): q for q in (channel_group[0], channel_group[-1])}.values():
        p.register_hook(functools.partial(report_gradient, names[id(p)]))
    if GROUP_CLIP:
        install_group_clip(optimizer)
    trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
    print(f"pass supervision: {moved:,} channel parameters at {CHANNEL_LR_SCALE} x the learning rate; "
          f"{trainable:,} trainable in all; groups {[len(g['params']) for g in optimizer.param_groups]}", flush=True)
    return optimizer


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if CARRY_GATE:
        carry.install()
    inkling.Inkling2LoopTextModel.forward = text_forward
    DistributedSFTTrainer.compute_loss = compute_loss
    DistributedSFTTrainer.create_optimizer = create_optimizer
    print(f"pass supervision: PASS_OFFSET={PASS_OFFSET} PASS_CAP={PASS_CAP} STEP_LOSS_WEIGHT={STEP_LOSS_WEIGHT} "
          f"OVER_PASSES={OVER_PASSES} MESSAGE_NOISE={MESSAGE_NOISE} CHANNEL_LR_SCALE={CHANNEL_LR_SCALE} "
          f"CARRY_GATE={CARRY_GATE}", flush=True)
    script, sys.argv = sys.argv[1], sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
    if not stats["forwards"]:
        raise SystemExit("no training forward went through pass supervision")
    print(f"pass supervision: done, {stats['forwards']} supervised forwards; {dict(sorted(stats.items()))}", flush=True)


if __name__ == "__main__":
    main()

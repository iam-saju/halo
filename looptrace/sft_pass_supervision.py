"""Run Halo's SFT script with pass-aligned step supervision on Inkling-2-Mini's loop.

Each training forward holds one program (packing off, batch size 1). It runs at depth + 1 loop passes (capped at
PASS_CAP), as sft_depth_passes.py does. In addition, after loop pass k (k = 1..depth) the post-loop layers, the
final norm and the LM head read that pass's state, and a cross-entropy term asks the answer position to predict the
value after step k of the asked variable's dependency chain. The loop then has to hold one more step per pass,
which is what extra passes would need to buy extra depth. The per-pass terms are averaged and added to the SFT loss
with weight STEP_LOSS_WEIGHT, scaled like the SFT loss. Eval forwards run upstream code at the configured count.

The text model's forward is replaced by a copy of transformers 5.24's Inkling2LoopTextModel.forward with the
per-pass readout added; outside training it calls the upstream forward unchanged.

Usage (inside the Halo image, from the Halo source root):
  python sft_pass_supervision.py scripts/training/sft.py <config.yaml>
"""

from __future__ import annotations

import functools
import os
import re
import runpy
import sys
from collections import Counter

import torch
import torch.nn.functional as F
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


def dependency_chain(code: str, query: str) -> list[int]:
    """Values along the longest chain of updates behind `query`'s final value, first step first (len == depth)."""
    items: list = []
    for line in code.split("\n"):
        if m := re.fullmatch(r"for _ in range\((\d+)\):", line):
            items.append((int(m.group(1)), []))
        elif m := re.fullmatch(r"( {4})?(\w) = (.+)", line):
            (items[-1][1] if m.group(1) else items).append((m.group(2), m.group(3)))
        else:
            raise ValueError(f"unparsed line {line!r}")
    env: dict[str, int] = {}
    chain: dict[str, list[int]] = {}

    def run(target: str, expr: str) -> None:
        reads = [v for v in re.findall(r"\b[a-z]\b", expr) if v in env]
        env[target] = eval(expr, {}, dict(env))  # expressions come from gen_programs, never user input
        longest = max((chain[r] for r in reads), key=len, default=None) if reads else None
        chain[target] = [] if longest is None else [*longest, env[target]]

    for it in items:
        if isinstance(it[0], int):
            for _ in range(it[0]):
                for s in it[1]:
                    run(*s)
        else:
            run(*it)
    return chain[query]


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
    passes = min(len(chain) + PASS_OFFSET, PASS_CAP)
    state["passes"] = passes
    stats[f"passes={passes}"] += 1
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
        hidden_states, block_states = pre_hidden, pre_blocks
        for loop_layer_idx, layer in enumerate(loop_layers):
            messages = self.message_input(previous_blocks, previous_hidden, loop_layer_idx)
            new = layer(hidden_states, block_states, messages, attention_mask=masks[layer.attention_type],
                        relative_distance=distances[layer.attention_type], conv_mask=masks["linear_attention"],
                        **common)
            if layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)],
                                         dim=-2)
            hidden_states = new
        if supervise and loop_idx < len(chain):
            read_out(loop_idx, hidden_states, block_states)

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


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    inkling.Inkling2LoopTextModel.forward = text_forward
    DistributedSFTTrainer.compute_loss = compute_loss
    script, sys.argv = sys.argv[1], sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
    if not stats["forwards"]:
        raise SystemExit("no training forward went through pass supervision")
    print(f"pass supervision: done, {stats['forwards']} supervised forwards; {dict(sorted(stats.items()))}", flush=True)


if __name__ == "__main__":
    main()

"""Interchange intervention training (IIT) on the state carried between Inkling-2-Mini's loop passes.

Runs inside sft_pass_supervision.py's patched trainer (list it after that wrapper). With probability IIT_PROB per
training forward it adds a loss on a fresh counterfactual pair from patch_passes.make_pair: program A runs without
gradient and its carried state (previous pass's hidden and block states, all tokens) after pass k is recorded;
program B runs `depth` passes with A's state swapped in as pass k + 1 starts. After every pass j > k the post-loop
layers read the answer position, and the target is the hybrid chain: A's step-k value carried through B's updates
k + 1..j. Recomputing B from its own input gives B's chain, which is now wrong, so only a model that computes on the
carried state can lower this loss. Inference is untouched. The term is averaged over the read-outs, weighted by
IIT_WEIGHT and scaled like the SFT loss.

Pairs use IIT_SEED (patch_passes.py evaluates on seed 901) and depths 2..IIT_MAX_DEPTH.

Usage (inside the Halo image): python sft_pass_supervision.py sft_iit.py scripts/training/sft.py <config.yaml>
"""

from __future__ import annotations

import functools
import os
import random
import runpy
import sys
from collections import Counter

import carry
import torch
import torch.nn.functional as F
from gen_programs import MOD, question
from patch_passes import hybrid, make_pair
from transformers import AutoTokenizer
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.models.inkling2_loop import modeling_inkling2_loop as inkling

from halo.trainers.sft import DistributedSFTTrainer

MODEL_ID = "thinkingmachines/TML-d24-varloop-research"
IIT_PROB = float(os.environ.get("IIT_PROB", "0.5"))
IIT_WEIGHT = float(os.environ.get("IIT_WEIGHT", "1.0"))
IIT_MAX_DEPTH = int(os.environ.get("IIT_MAX_DEPTH", "3"))
IIT_SEED = int(os.environ.get("IIT_SEED", "4242"))

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
VALUE_IDS = [tokenizer(str(v), add_special_tokens=False)["input_ids"][0] for v in range(MOD)]
rng = random.Random(IIT_SEED)
stats: Counter = Counter()
window: Counter = Counter()
upstream_compute_loss = DistributedSFTTrainer.compute_loss


def encode(code: str, query: str, device) -> torch.Tensor:
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": question({"code": code, "query": query})}],
                                           tokenize=False)
    ids = tokenizer(prompt + "<|message_model|><|content_text|>", add_special_tokens=False)["input_ids"]
    return torch.tensor([ids], device=device)


def draw_pair(device):
    """A matched pair with equal token layout and a swap point whose hybrid is on neither chain."""
    while True:
        depth = rng.randint(2, IIT_MAX_DEPTH)
        a_code, b_code, q, a_ch, b_ch, b_c = make_pair(rng, depth)
        ida, idb = encode(a_code, q, device), encode(b_code, q, device)
        if ida.shape != idb.shape:
            continue
        seen = set(a_ch) | set(b_ch)
        ks = [k for k in range(1, depth) if hybrid(a_ch, b_c, k) not in seen]
        if ks:
            k = rng.choice(ks)
            targets = [(a_ch[k - 1] + sum(b_c[k:j])) % MOD for j in range(k + 1, depth + 1)]
            return ida, idb, depth, k, targets


def loop_run(text, ids, passes, *, record_at=None, inject=None, read_from=None, head=None):
    """The loop forward on one sequence. Returns the carried state after pass `record_at`, or logits at the last
    token read after every pass >= `read_from` (with `inject` = (k, state) swapped in as pass k + 1 starts)."""
    emb = text.embed_tokens(ids)
    pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
    mk = {"config": text.config, "inputs_embeds": emb, "attention_mask": None, "cache": None, "position_ids": pos}
    masks = {"full_attention": create_causal_mask(**mk), "sliding_attention": create_sliding_window_causal_mask(**mk),
             "linear_attention": create_recurrent_attention_mask(**mk)}
    dist = {"full_attention": inkling.get_relative_distance(emb, None, is_sliding=False),
            "sliding_attention": inkling.get_relative_distance(emb, None, is_sliding=True)}
    common = {"cache": None, "position_ids": pos}

    def run(layers, h, b, carried=None):
        for idx, layer in enumerate(layers):
            extra = () if carried is None else (text.message_input(carried[1], carried[0], idx),)
            new = layer(h, b, *extra, attention_mask=masks[layer.attention_type],
                        relative_distance=dist[layer.attention_type], conv_mask=masks["linear_attention"], **common)
            if layer.is_block_boundary:
                b = torch.cat([b, h.unsqueeze(-2)], dim=-2)
            h = new
        return h, b

    start, end = text.config.loop_layer_index_start, text.config.loop_layer_index_end
    loop, post = text.layers[start:end], text.layers[end:]
    pre_h, pre_b = run(text.layers[:start], emb, emb.new_zeros(*emb.shape[:-1], 0, emb.shape[-1]))
    n_pre = pre_b.shape[-2]
    logits = []

    def read(h, b):
        h2, b2 = run(post, h, b)
        h2 = text.norm(text.final_input(b2, h2)[0]).to(emb.dtype)
        lm_head, softcap = head
        logits.append(softcap(lm_head(h2[:, -1]).float())[0])

    h, b = run(loop, pre_h, pre_b)
    for p in range(1, passes + 1):
        if p > 1:
            carried = (h, b[..., n_pre + 1 :, :])
            if inject is not None and inject[0] == p - 1:
                carried = inject[1]
            h, b = run(loop, carry.start(text, pre_h, carried[0]), pre_b, carried)
        if record_at == p:
            return h, b[..., n_pre + 1 :, :]
        if read_from is not None and p >= read_from:
            read(h, b)
    return logits


@functools.wraps(upstream_compute_loss)
def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
    result = upstream_compute_loss(self, model, inputs, return_outputs=return_outputs,
                                   num_items_in_batch=num_items_in_batch)
    if not model.training or rng.random() >= IIT_PROB:
        return result
    text = next(m for m in model.modules() if isinstance(m, inkling.Inkling2LoopTextModel))
    top = next(m for m in model.modules() if isinstance(m, inkling.Inkling2LoopForConditionalGeneration))
    ida, idb, depth, k, targets = draw_pair(inputs["input_ids"].device)
    with torch.no_grad():
        src = loop_run(text, ida, depth, record_at=k)
    src = tuple(t.detach() for t in src)
    logits = loop_run(text, idb, depth, inject=(k, src), read_from=k + 1, head=(top.lm_head, top.logit_softcap))
    target = torch.tensor([VALUE_IDS[t] for t in targets], device=idb.device)
    stacked = torch.stack(logits)
    iit_loss = F.cross_entropy(stacked, target)
    scale = 1.0
    if num_items_in_batch is not None:
        scale = float((inputs["labels"] != -100).sum()) / float(num_items_in_batch)
    stats["iit_forwards"] += 1
    window["loss"] += float(iit_loss)
    window["final_hits"] += int(stacked[-1].argmax().item() == target[-1].item())
    window["n"] += 1
    if stats["iit_forwards"] <= 4 or stats["iit_forwards"] % 100 == 0:
        print(f"iit: forward {stats['iit_forwards']}, last {window['n']}: mean loss {window['loss'] / window['n']:.3f}, "
              f"final hybrid accuracy {window['final_hits'] / window['n']:.3f} (depth {depth}, k {k})", flush=True)
        window.clear()
    term = IIT_WEIGHT * scale * iit_loss
    if return_outputs:
        loss, outputs = result
        return loss + term, outputs
    return result + term


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    DistributedSFTTrainer.compute_loss = compute_loss
    print(f"iit: IIT_PROB={IIT_PROB} IIT_WEIGHT={IIT_WEIGHT} IIT_MAX_DEPTH={IIT_MAX_DEPTH} IIT_SEED={IIT_SEED}",
          flush=True)
    script, sys.argv = sys.argv[1], sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
    if not stats["iit_forwards"]:
        raise SystemExit("no training forward got the IIT term")
    print(f"iit: done, {stats['iit_forwards']} IIT forwards", flush=True)


if __name__ == "__main__":
    main()

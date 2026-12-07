"""Causal test of the silent trace: swap the state carried between loop passes from program A into program B.

Each pair shares one structure, `x` updated d times by `(x + c) % 100` among distractors, with different starting
values and constants. Run B for d passes, and as pass k + 1 starts replace B's carried state (the previous pass's
hidden and block states) with A's after pass k. If pass k holds step k and later passes compute on it, B answers the
hybrid: A's step-k value carried through B's remaining updates, a number neither program computes. Swaps cover all
tokens, the answer position only, or every token but the answer position. Controls: no swap (B's own answer) and a
self-swap (B's own state, which must change nothing). The re-implemented loop is checked against the model's own
forward before any swap counts.

Usage (Halo image, one GPU):
  python looptrace/patch_passes.py --adapter sajuofficial/looptrace-sft-passsup:checkpoint-825 --pairs 300
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.models.inkling2_loop import modeling_inkling2_loop as inkling

try:
    import carry
    from gen_programs import MOD, VAR_NAMES, question
except ImportError:  # on HF Jobs the launcher pastes gen_programs.py and carry.py above this file
    carry = sys.modules[__name__]

MODEL_ID = "thinkingmachines/TML-d24-varloop-research"
SPANS = ("all", "answer", "code")
KINDS = ("hybrid", "B answer", "A answer", "A step k", "B step k", "other")


def make_loop_pair(rng: random.Random, depth: int) -> tuple[str, str, str, list[int], list[int], list[int]]:
    """`x` updated by one constant inside `for _ in range(depth)`; A and B differ in start and constant."""
    names = rng.sample(VAR_NAMES, 2)
    q, v = names
    noise, v0 = rng.randint(1, 9), rng.randint(0, 20)
    a_start, b_start = rng.sample(range(0, 21), 2)
    a_c = rng.randint(1, 9)
    b_c = rng.choice([c for c in range(1, 10) if c != a_c])

    def program(start: int, c: int) -> str:
        return (f"{q} = {start}\n{v} = {v0}\nfor _ in range({depth}):\n    {q} = ({q} + {c}) % {MOD}\n"
                f"{v} = ({v} + {noise}) % {MOD}")

    chain = lambda start, c: [(start + c * (i + 1)) % MOD for i in range(depth)]  # noqa: E731
    return program(a_start, a_c), program(b_start, b_c), q, chain(a_start, a_c), chain(b_start, b_c), [b_c] * depth


def make_branch_pair(rng: random.Random, depth: int) -> tuple[str, str, str, list[int], list[int], list[int]]:
    """Each of the `depth` steps is an if/else on a distractor; the branch taken is shared by A and B, the constants
    in both arms differ."""
    q, v = rng.sample(VAR_NAMES, 2)
    v0 = rng.randint(0, 20)
    tests = [rng.randint(0, 20) for _ in range(depth)]
    taken = [v0 > t for t in tests]
    a_start, b_start = rng.sample(range(0, 21), 2)
    a_arms = [(rng.randint(1, 9), rng.randint(1, 9)) for _ in range(depth)]
    b_arms = [tuple(rng.choice([c for c in range(1, 10) if c != a]) for a in arms) for arms in a_arms]

    def program(start: int, arms: list[tuple[int, int]]) -> str:
        lines = [f"{q} = {start}", f"{v} = {v0}"]
        for t, (c1, c2) in zip(tests, arms):
            lines += [f"if {v} > {t}:", f"    {q} = ({q} + {c1}) % {MOD}", "else:", f"    {q} = ({q} + {c2}) % {MOD}"]
        return "\n".join(lines)

    def consts(arms):
        return [c1 if tk else c2 for tk, (c1, c2) in zip(taken, arms)]

    chain = lambda start, cs: [(start + sum(cs[: i + 1])) % MOD for i in range(len(cs))]  # noqa: E731
    a_c, b_c = consts(a_arms), consts(b_arms)
    return program(a_start, a_arms), program(b_start, b_arms), q, chain(a_start, a_c), chain(b_start, b_c), b_c


def make_pair(rng: random.Random, depth: int, structure: str = "chain") -> tuple[str, str, str, list[int], list[int],
                                                                                 list[int]]:
    """Two programs of one structure. Returns their code, the query and, per pair, A's and B's chain values and
    B's constants (so the hybrid can be computed for any swap point)."""
    if structure == "loop":
        return make_loop_pair(rng, depth)
    if structure == "branch":
        return make_branch_pair(rng, depth)
    names = rng.sample(VAR_NAMES, 3)
    q, others = names[0], names[1:]
    layout = ["init"] * 3 + ["step"] * depth + ["noise"] * rng.randint(1, 2)
    head, tail = layout[:3], layout[3:]
    rng.shuffle(tail)
    layout = head + tail

    def program(start: int, consts: list[int], noise: list[int]) -> str:
        lines, s, n = [], iter(consts), iter(noise)
        for i, kind in enumerate(layout):
            if kind == "init":
                lines.append(f"{names[i]} = {start if names[i] == q else rng_inits[names[i]]}")
            elif kind == "step":
                lines.append(f"{q} = ({q} + {next(s)}) % {MOD}")
            else:
                v = others[0]
                lines.append(f"{v} = ({v} + {next(n)}) % {MOD}")
        return "\n".join(lines)

    rng_inits = {v: rng.randint(0, 20) for v in others}
    noise = [rng.randint(1, 9) for _ in range(layout.count("noise"))]
    a_start, b_start = rng.sample(range(0, 21), 2)
    a_c = [rng.randint(1, 9) for _ in range(depth)]
    b_c = [rng.choice([c for c in range(1, 10) if c != a]) for a in a_c]
    chain = lambda start, cs: [(start + sum(cs[: i + 1])) % MOD for i in range(len(cs))]  # noqa: E731
    return program(a_start, a_c, noise), program(b_start, b_c, noise), q, chain(a_start, a_c), chain(b_start, b_c), b_c


def hybrid(a_chain: list[int], b_consts: list[int], k: int) -> int:
    return (a_chain[k - 1] + sum(b_consts[k:])) % MOD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="HF repo holding a Halo LoRA save, optionally repo:subfolder")
    ap.add_argument("--pairs", type=int, default=300, help="pairs per depth")
    ap.add_argument("--depths", default="2,3")
    ap.add_argument("--seed", type=int, default=901)
    ap.add_argument("--structure", default="chain", choices=("chain", "loop", "branch"),
                    help="pair programs: straight-line chain, one for loop, or an if/else per step")
    ap.add_argument("--carry", action="store_true", help="the adapter trains carry.py's gate (CARRY_GATE=1)")
    args = ap.parse_args()

    if args.carry:
        carry.install()
    tok = AutoProcessor.from_pretrained(MODEL_ID).tokenizer
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    repo, _, sub = args.adapter.partition(":")
    model = PeftModel.from_pretrained(model, repo, subfolder=sub or None).eval()
    text = next(m for m in model.modules() if isinstance(m, inkling.Inkling2LoopTextModel))
    head = next(m for m in model.modules() if isinstance(m, inkling.Inkling2LoopForConditionalGeneration))
    cand = torch.tensor([tok(str(v), add_special_tokens=False)["input_ids"][0] for v in range(MOD)], device="cuda")
    start, end = text.config.loop_layer_index_start, text.config.loop_layer_index_end

    def encode(code: str, query: str) -> torch.Tensor:
        prompt = tok.apply_chat_template([{"role": "user", "content": question({"code": code, "query": query})}],
                                         tokenize=False)
        ids = tok(prompt + "<|message_model|><|content_text|>", add_special_tokens=False)["input_ids"]
        return torch.tensor([ids], device="cuda")

    def run_layers(layers, h, blocks, masks, dist, common, messages_from=None):
        for idx, layer in enumerate(layers):
            extra = () if messages_from is None else (text.message_input(*messages_from, idx),)
            new = layer(h, blocks, *extra, attention_mask=masks[layer.attention_type],
                        relative_distance=dist[layer.attention_type], conv_mask=masks["linear_attention"], **common)
            if layer.is_block_boundary:
                blocks = torch.cat([blocks, h.unsqueeze(-2)], dim=-2)
            h = new
        return h, blocks

    @torch.no_grad()
    def loop_forward(ids: torch.Tensor, passes: int, record: dict | None = None, inject: tuple | None = None,
                     use_carry: bool = True):
        """Answer scores over 0-99 after `passes` passes. `record` gets the carried state after each pass;
        `inject` = (k, (hidden, blocks), positions) swaps it in as pass k + 1 starts."""
        emb = text.embed_tokens(ids)
        pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        mk = {"config": text.config, "inputs_embeds": emb, "attention_mask": None, "cache": None, "position_ids": pos}
        masks = {"full_attention": create_causal_mask(**mk), "sliding_attention": create_sliding_window_causal_mask(**mk),
                 "linear_attention": create_recurrent_attention_mask(**mk)}
        dist = {"full_attention": inkling.get_relative_distance(emb, None, is_sliding=False),
                "sliding_attention": inkling.get_relative_distance(emb, None, is_sliding=True)}
        common = {"cache": None, "position_ids": pos}
        blocks = emb.new_zeros(*emb.shape[:-1], 0, emb.shape[-1])
        pre_h, pre_b = run_layers(text.layers[:start], emb, blocks, masks, dist, common)
        n_pre = pre_b.shape[-2]
        loop = text.layers[start:end]
        h, b = run_layers(loop, pre_h, pre_b, masks, dist, common)
        for k in range(1, passes):
            carried = (h, b[..., n_pre + 1 :, :])
            if record is not None:
                record[k] = carried
            if inject is not None and inject[0] == k:
                src, where = inject[1], inject[2]
                carried = tuple(torch.where(where.view(1, -1, *[1] * (c.dim() - 2)), s, c) for c, s in zip(carried, src, strict=True))
            h0 = carry.start(text, pre_h, carried[0]) if use_carry else pre_h
            h, b = run_layers(loop, h0, pre_b, masks, dist, common, messages_from=(carried[1], carried[0]))
        h, b = run_layers(text.layers[end:], h, b, masks, dist, common)
        h = text.norm(text.final_input(b, h)[0]).to(emb.dtype)
        return head.logit_softcap(head.lm_head(h[:, -1])).float()[0, cand]

    rng = random.Random(args.seed)
    # check: the re-implemented loop must match the model's own forward
    worst, agree = 0.0, 0
    base_cfg = model.get_base_model().config
    cfgs = list({id(c): c for c in (base_cfg, getattr(base_cfg, "text_config", base_cfg))}.values())
    for i in range(12):
        a_code, _, q, _, _, _ = make_pair(rng, 2 + i % 2)
        ids, passes = encode(a_code, q), 2 + i % 3
        for c in cfgs:
            if hasattr(c, "loop_num_passes"):
                c.loop_num_passes = passes
        with torch.no_grad():
            ref = model(input_ids=ids).logits.float()[0, -1, cand]
        ours = loop_forward(ids, passes, use_carry=False)  # upstream has no gate
        worst = max(worst, (ref.log_softmax(-1) - ours.log_softmax(-1)).abs().max().item())
        agree += int(ref.argmax() == ours.argmax())
    if args.carry:
        print(f"carry gate |g| mean/max {carry.stats(text)}", flush=True)
    print(f"CHECK loop re-implementation vs model forward: argmax agrees {agree}/12, max |dlogp| {worst:.3e}",
          flush=True)
    if agree < 12:
        raise SystemExit("the re-implemented loop does not match the model; swap results would mean nothing")

    for depth in map(int, args.depths.split(",")):
        tallies: dict[tuple, Counter] = {}
        made = tries = 0
        while made < args.pairs:
            tries += 1
            a_code, b_code, q, a_ch, b_ch, b_c = make_pair(rng, depth, args.structure)
            ida, idb = encode(a_code, q), encode(b_code, q)
            if ida.shape != idb.shape:
                continue
            seen = set(a_ch) | set(b_ch)
            ks = [k for k in range(1, depth) if hybrid(a_ch, b_c, k) not in seen]
            if not ks:
                continue
            made += 1
            diff = (ida != idb)[0]
            spans = {"all": torch.ones_like(diff), "answer": torch.zeros_like(diff), "code": torch.ones_like(diff)}
            spans["answer"][-1] = True
            spans["code"][-1] = False
            rec_a, rec_b = {}, {}
            loop_forward(ida, depth, record=rec_a)
            plain = int(loop_forward(idb, depth, record=rec_b).argmax())
            tallies.setdefault(("none", 0), Counter())[plain == b_ch[-1]] += 1
            for k in ks:
                labels = {hybrid(a_ch, b_c, k): "hybrid", b_ch[-1]: "B answer", a_ch[-1]: "A answer",
                          a_ch[k - 1]: "A step k", b_ch[k - 1]: "B step k"}
                same = int(loop_forward(idb, depth, inject=(k, rec_b[k], spans["all"])).argmax())
                tallies.setdefault(("self", k), Counter())[same == plain] += 1
                for span in SPANS:
                    got = int(loop_forward(idb, depth, inject=(k, rec_a[k], spans[span])).argmax())
                    tallies.setdefault((span, k), Counter())[labels.get(got, "other")] += 1
                    print("ROW " + json.dumps({"depth": depth, "k": k, "span": span, "got": got,
                                               "hybrid": hybrid(a_ch, b_c, k), "a": a_ch, "b": b_ch}), flush=True)
        print(f"\n=== {args.structure} depth {depth}: {made} pairs ({tries} drawn), {depth} passes, swap as pass k + 1 starts ===")
        n = tallies[("none", 0)]
        print(f"no swap: B's own answer {n[True]}/{sum(n.values())}")
        for (span, k), c in sorted(tallies.items()):
            if span == "self":
                print(f"self-swap k={k}: unchanged {c[True]}/{sum(c.values())}")
        for (span, k), c in sorted(tallies.items()):
            if span in SPANS:
                tot = sum(c.values())
                print(f"swap {span:<6} k={k} n={tot}: " + ", ".join(f"{kd} {100 * c[kd] / tot:.1f}%" for kd in KINDS))


if __name__ == "__main__":
    main()

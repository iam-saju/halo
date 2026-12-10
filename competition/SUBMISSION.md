# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/TML-d24-varloop-research
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: none
- Team lead: @iam-saju
- Branch of the public fork that holds the final code: `work` in https://github.com/iam-saju/halo
- Writeup: https://huggingface.co/spaces/sajuofficial/looptrace-writeup


## What changed and why

Inkling's looped research model can run its layers several times per token. We post-trained it with Halo LoRA to
give the final value of a variable in a short generated Python program (arithmetic mod 100) with the number alone,
no written reasoning, and then asked whether its loop passes compute the steps. Depth is the length of the chain of
updates behind the asked variable.

1. **Answer-only SFT** (`sajuofficial/looptrace-sft-frontier`, the headline adapter): 9,996 programs at depths 1-12,
   then 25,004 more at depths 2-8. Eight controls did not lift it: a stepwise curriculum, random pass counts,
   training the inter-pass gates, offline GRPO, training at 5 passes, depth-matched pass counts, and training the
   inter-pass channel or the MoE routers with a step loss.
2. **Pass supervision** (`sft_pass_supervision.py`, `sajuofficial/looptrace-sft-passsup`): each pass is trained on
   the next chain step. Passes become readable: after pass 1, 90.4% of programs read out step 1 (88.4% with a `for`
   loop, 94.5% straight-line). At pass 2, programs with a `for` loop stall 4.7x as often (13.1% vs 2.8%).
3. **They are not causal.** Swapping the state carried out of pass k from program A into program B
   (`patch_passes.py`) gives the hybrid answer (A's step k pushed through B's later steps) only 0.7-6.3% of the time:
   later passes rebuild the trace from the program.
4. **Swap training (IIT)** (`sft_iit.py`, `sajuofficial/looptrace-sft-iit2`, unmodified architecture): 400 steps of
   an extra loss on fresh swapped pairs. On held-out pairs, the hybrid answer rises to 95.9-100% at depths 2-3.
   Swapping only the answer position gives 0%: the computation lives in the code tokens, not the answer slot.
5. **Ablation, changed architecture: carry gate + hold loss** (`carry.py`, `sajuofficial/looptrace-sft-carry-hold`).
   A 2,304-parameter gate lets each pass start from the previous pass's output; a hold loss trains extra passes to
   keep the answer. Held-out swaps give the hybrid 85.6-100% at depths 2-6 (answer slot only: 0-1.1%), accuracy no
   longer falls with extra passes (23.2% at 5 passes, 21.8% at 13), and CRUXEval reaches 34.5% at 5 passes. The gate
   opened further (mean 0.16 -> 0.22, max 0.63 -> 0.77) when training added depth 4-6 pairs and the hold loss.

## Result

100-way answer accuracy at 3 loop passes on 1,200 fresh programs (100 per depth, depths 1-12), one RTX 6000 PRO,
greedy single forward pass: base model 1.33%, trained adapter 27.58%. Per depth, base and trained:
1: 3 and 100, 2: 2 and 93, 3: 0 and 49, 4: 3 and 32, 5: 1 and 15, 6: 1 and 15, 7: 4 and 6, 8: 0 and 6,
9: 0 and 4, 10: 0 and 8, 11: 2 and 1, 12: 0 and 2. Chance is 1%. CRUXEval output prediction (800 items), exact
match, no written reasoning: base 13.5% and trained 36.9% at 3 passes, 19.8% and 38.2% at 5 passes (the base model
is scored after an empty thinking block). Swap-test causality: 0.7-6.3% before swap training, 95.9-100% after.

## How to reproduce

```bash
python looptrace/score_trace.py --adapter sajuofficial/looptrace-sft-frontier:checkpoint-1562 --sets big --variants natural --passes 3
python looptrace/patch_passes.py --adapter sajuofficial/looptrace-sft-iit2:checkpoint-400 --pairs 300 --depths 2,3
python looptrace/patch_passes.py --adapter sajuofficial/looptrace-sft-carry-hold:checkpoint-400 --carry --pairs 200 --depths 4,5 --seed 902
python looptrace/cli.py xray --programs looptrace/results/programs_big.jsonl --log looptrace/results/passsup_passes1-5.log --tag big/ --by structure
```

One GPU each (RTX 6000 PRO, a few minutes after the model download); `xray` runs on CPU from the committed logs and
the exact scored programs. Every number here has its log in `looptrace/results/`.

## Training recipe and data

Halo LoRA (r 16, alpha 32) on the text tower's attention projections, routed experts frozen, one RTX 6000 PRO,
lr 1e-4 cosine, packing at 2,048 tokens (`looptrace/configs/sft_frontier.yaml`, launched by
`looptrace/hf_launch.py frontier`). Every training and eval program comes from our generator
`looptrace/gen_programs.py`: no external data, no model-written text. Fresh items for any depth and seed:
`python looptrace/gen_programs.py --n 2000 --min-depth 1 --max-depth 12 --seed <new> --out fresh.jsonl`, then
`score_trace.py` on that file. The training sets (`build_sft_data.py`, `build_frontier_data.py`) are deduplicated
against every eval split. Scoring is deterministic, so three seeds of the eval give identical numbers; fresh
generator seeds are the meaningful repeat. CRUXEval is the usefulness check: real Python functions the model never
trained on.

## What it builds on

Stepwise internalisation (Deng et al. 2024, https://arxiv.org/abs/2405.14838), the base model
thinkingmachines/TML-d24-varloop-research, CRUXEval (Gu et al. 2024, cruxeval-org/cruxeval), interchange
intervention training (Geiger et al. 2022, https://arxiv.org/abs/2112.00826).

## Limits

- **Narrow program form.** The causal steering holds on the trained straight-line chains. Zero-shot on `for`-loop
  and `if/else` pairs, held-out swaps give the hybrid only 0-14% of the time for both IIT adapters.
- **No depth extrapolation.** Depths 7-12 stay at 0-10% for every adapter; held-out depths 13-20 stay at chance.
  The swap pairs are easy chains, while benchmark programs have distractors and loops.
- **Carry gate by construction.** The gate (max 0.77 open) passes the previous pass's output into the next more directly, so a swap moves the answer more easily; its depth 4-6 gain is partly the architecture, not only learned computation.
- **One training seed.** Each training run is n=1; scoring is deterministic and the headline eval was repeated three times.
- **Routed experts frozen.** The 128 routed MoE experts were never trained (one GPU); full fine-tuning may differ.
- **General ability drops on math.** GSM8K (100 test items): base 94%, headline adapter 42%, swap-trained 39%: the
  adapters answer with a bare number. MMLU 77-78% and an IFEval subset 69-72% for the adapters (`looptrace/results/general_*.log`).
  Replay of the base model's own replies (`build_replay_data.py`, `configs/sft_replay.yaml`) is the planned fix, not yet run.
- Synthetic training data; scoring is a deterministic teacher-forced 100-way choice (three runs per side identical).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @iam-saju, 2026-12-03

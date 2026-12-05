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

Inkling's looped research model can run its layers several times per token. We post-trained it with Halo to
answer code-tracing questions (the final value of a variable in a short generated Python program, arithmetic mod 100)
with the number alone, no written reasoning. The training is LoRA SFT on answer-only replies: 4 epochs on 9,996
programs at depths 1-12, then 2 epochs on those plus 25,004 programs at depths 2-8 (`looptrace/`). Depth is the
length of the longest chain of updates behind the asked variable. Controls showed what does not help: a stepwise
curriculum, random pass counts, training the inter-pass gates, offline GRPO, training at 5 passes, and training at depth-matched pass counts.
Supervising each loop pass with the value after the next step of the chain (`sft_pass_supervision.py`) made
each pass carry one step: a depth-d program stays near chance until it gets d passes. It did not raise accuracy,
and depths past the trained range stayed at chance. Also training the inter-pass channel (message gates and
message queries) or the MoE routers with the step loss left per-step accuracy where it was.
The pass-supervised adapter (sajuofficial/looptrace-sft-passsup) still transfers to real code: CRUXEval
30.8% at 3 passes against the base model's 13.5%, below the headline adapter's 36.9%, so readable passes cost
about 6 points there.

## Result

100-way answer accuracy at 3 loop passes on 1,200 fresh programs (100 per depth, depths 1-12), one RTX 6000 PRO,
greedy single forward pass, no sampling: base model 1.33%, trained adapter 27.58%. Per depth, base and trained:
1: 3 and 100, 2: 2 and 93, 3: 0 and 49, 4: 3 and 32, 5: 1 and 15, 6: 1 and 15, 7: 4 and 6, 8: 0 and 6,
9: 0 and 4, 10: 0 and 8, 11: 2 and 1, 12: 0 and 2. Chance is 1%.

Transfer to real code, CRUXEval output prediction (800 items), greedy exact match with no written reasoning:
base 13.5% and trained 36.9% at 3 passes, 19.8% and 38.2% at 5 passes. The base model is scored after an empty
thinking block, since in the trained reply format it opens a thinking block and scores 0%.

## How to reproduce

```bash
python looptrace/score_trace.py --adapter sajuofficial/looptrace-sft-frontier:checkpoint-1562 --sets big --variants natural --passes 3
# CRUXEval: --sets cruxeval --variants natural,empty_think --passes 3,5
# Pass-supervised adapter on CRUXEval: --adapter sajuofficial/looptrace-sft-passsup:checkpoint-825 --sets cruxeval --variants natural --passes 1,2,3,4,5
```

One GPU, measured on an RTX 6000 PRO, about 5 minutes after the model download. Without `--adapter` it scores the base model.

As a benchmark for any looped model, `looptrace/cli.py` wraps three steps: `generate` writes fresh programs with a known
dependency depth, `score` runs the scorer above, and `xray` sorts each pass's answer into failure kinds. The pass-supervision
x-ray in the writeup reproduces on CPU from the committed logs:

```bash
python looptrace/cli.py xray --programs test_big.jsonl --log looptrace/results/passsup_passes1-5.log --tag big/ --by structure
```

`test_big.jsonl` is in the public dataset sajuofficial/looptrace-nocot-trace.

## What it builds on

The stepwise-internalisation curriculum we tested (and found no gain from) follows Deng et al. 2024,
https://arxiv.org/abs/2405.14838. The base model is thinkingmachines/TML-d24-varloop-research. The
real-code check uses CRUXEval (Gu et al. 2024, cruxeval-org/cruxeval). The step-level reward idea in our next steps
comes from SemiAnalysis, "RL Environments and RL for Science".

## Limits

Classifying wrong per-pass answers shows the limit is advancing and keeping track of state (stalls, and values from the
wrong variable or iteration), not near-miss arithmetic. Programs with a `for` loop stall earlier than straight-line ones. Depths 7 and up stay near chance, and held-out depths 13-20 stay at chance. Accuracy peaks at the pass count the
model was trained at (3); extra passes do not add depth. Training programs are synthetic; exact match on CRUXEval
also requires stopping right after the value. Scoring is a teacher-forced 100-way choice and deterministic: three runs per side gave identical results (logs in looptrace/results/).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @iam-saju, 2026-12-03

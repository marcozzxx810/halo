# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-E4B-it
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @marcozzxx810
- Branch of the public fork that holds the final code: pending final publication; private work is on `work`.

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

This study evaluates Halo post-training for dual-arm manipulation using RGB images and measured robot state. The archived-checkpoint diagnostic is recorded in [robotics/ARCHIVED_PROBE.md](robotics/ARCHIVED_PROBE.md). The completed training pair and development pilot are recorded in [robotics/CONTRACT_SFT.md](robotics/CONTRACT_SFT.md). Independent review retained M1 for exploration. The following [self-distillation attempt](robotics/SELF_DISTILL.md) is blocked before training; no M2 result is reported.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

- [TOWER](https://github.com/tower-benchmark/TOWER) and the participant's earlier TOWER diagnostics.
- [TOWER-SimData](https://huggingface.co/datasets/tower-benchmark/TOWER-SimData) demonstrations.
- [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) instruction model.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

No final result or clean-environment reproduction is reported yet. Earlier robotics rollouts are development diagnostics, not formal benchmark submissions.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @marcozzxx810, 2026-12-02.
- The participant confirmed installation of the Halo Competition App on the private copy with only that repository selected, the cutoff and public submission requirements, how App snapshots record work, and the team limit.

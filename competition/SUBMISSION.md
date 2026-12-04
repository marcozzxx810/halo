# Submission

Track: `opt-gemma`; category: `sft-step-time`; Team lead: @marcozzxx810.
Target model: `google/gemma-4-26B-A4B-it`; development model: `google/gemma-4-E4B-it`.
Private branch: `opt-gemma-gpu`; public final branch pending. This independent
GPU draft starts at `db5cca3f`; the separate `opt-gemma` CPU branch is unchanged.

## Method and qualification

Wide-head causal attention uses TMA and fused K/V gradients for shared K/V, or
split-D native-GQA kernels for distinct K/V. Gemma 4 labelled training uses
chunked in-place softcap CE. CPU imports tolerate missing Triton; unsupported
attention calls and eval/unlabelled head calls retain their existing paths.
The [qualification summary](opt_gemma_gpu/QUALIFICATION.md) links compact receipts
with every measured point, OOM, slowdown and parity limit. These are supplied
SM90 development results on NVIDIA L20Y in the public Hopper 1.3.0 image.

## Reproduction and pending gates

Planned reference launch (unmeasured on eligible hardware):
`python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 1024x1`.
The manifest names the unchanged reference config; a complete `compare.py run`
on 2x H200 must cover all required points and repeats before any formal result.
NVIDIA L20Y is outside the strict hardware enum. `run.hardware`, runtime and
formal results remain unfilled. A public writeup, clean public-image reproduction,
publication and explicit user authorization remain pending. `final_review: false`
and `formal_eligible: false` remain; no public fork is created or updated.

## Reused work and limits

The manifest lists Halo, Gemma 4, Triton and the Liger / Cut Cross-Entropy survey
references. Agents: Antigravity / gemini-4-neon and T3 Code / Codex / gpt-6-astra.
Best-use tracks: none. The qualification is single-GPU and does not establish
formal H200, distributed, Blackwell or exact packaged-commit GPU parity.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @marcozzxx810, 2026-12-02.
- The participant confirmed installation of the Halo Competition App on the private copy with only that repository selected, the cutoff and public submission requirements, how App snapshots record work, and the team limit.

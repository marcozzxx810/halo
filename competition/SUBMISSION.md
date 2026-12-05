# Submission

Track: `opt-gemma`; category: `sft-step-time`; Team lead: @marcozzxx810.
Model: `google/gemma-4-26B-A4B-it`; row: `gemma4-26b-a4b-sft-ep2`.
The private branch is `opt-gemma-gpu`; the public final branch is pending.
Measured V5 commit: `e7df53350a12ba004637204e458dad3fa6d939e2`; base: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

## Method and result

V3 introduced batched Gemma 4 MoE, wide-head attention and softcap cross-entropy.
V4 added staged SM90 multi-tensor AdamWBF16, cached gradient membership and mask metadata.
V5 adds deferred expert gradient division, cached optimizer launch tables, an SM90 register
policy and batched FlexAttention. Separate official runs against base report judged gains
of `1.2544×` for V3, `1.2517×` for V4 and `1.3246×` for V5, with `1/5`, `3/5` and `4/5`
fitting points outside noise respectively. These runs do not isolate each version's added gain.

The supplied V5 run on 2× NVIDIA H200 reports `1.3246× / +32.46%` judged gain,
from `4777.4` to `6328.1 tokens/s/GPU`, and a `1.3415×` raw five-point geomean.
All five fitting points are faster than base, with `0` regressions; `4/5` are outside noise.
All seven comparator checks PASS across three repeats, with matching `627/627` optimizer
update records. Stage 1 verifies `201/201` CPU tests and SM90 bitwise GPU parity.
The broader FlexAttention suite records 20 passes and two setup errors in the preserved receipt.
Sequences 8k, 16k and 32k do not fit on either side. The full comparator took `4061.2` seconds,
recorded as `67.7` minutes; the benchmark kit and measured checkout remained unchanged.

## Best-use tracks

Best-use tracks: **Modal** (`modal`). Modal hosted CPU-16 preparation qualification and
2× H200 verification using pinned bundles, persistent Volume v2 assets and staged parity gates.
V5 app `ap-10meCnAIRjZXiofQPaThZ3` produced the supplied terminal receipts.
Robotics PPU training did NOT run on Modal. Public demo and video URLs remain empty.

## Reproduction and receipts

`python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep2 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`

The [qualification](opt_gemma_gpu/QUALIFICATION.md) links the verbatim report, result,
full official summary, Stage 1 parity receipt and source hashes. The inherited full-sweep
command still needs a verified clean single-point judge command within the 30-minute budget.

## Reused work and remaining gates

The manifest credits Halo, Gemma 4, Triton, Liger Kernel and Cut Cross-Entropy, and records
Antigravity / gemini-4-neon and T3 Code / Codex / gpt-6-astra as agents.
`final_review: false` and `writeup: ""` remain pending a public writeup and owner authorization.
The public fork, partner URL and clean anonymous reproduction remain pending.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @marcozzxx810, 2026-12-02.
- The participant confirmed installation of the Halo Competition App on the private copy with only that repository selected, the cutoff and public submission requirements, how App snapshots record work, and the team limit.

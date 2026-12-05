# Submission

Track: `opt-gemma`; category: `sft-step-time`; Team lead: @marcozzxx810.
Model: `google/gemma-4-26B-A4B-it`; row: `gemma4-26b-a4b-sft-ep2`.
The private branch is `opt-gemma-gpu`; the public final branch is pending.
Measured V6 commit: `0d978a265acb3d25ecfdd8de9d5efce1201d5fa7`; base: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

## Method and result

V3 introduced batched Gemma 4 MoE, wide-head attention and softcap cross-entropy.
V4 added staged SM90 AdamWBF16, cached gradient membership, early denominator resolution
and mask metadata. V5 added deferred expert gradient division, cached optimizer launch
tables, an SM90 register policy and batched FlexAttention. V6 uses CPU/Gloo for world
control-plane collectives with `HALO_CPU_CONTROL_COLLECTIVES`, and a device-resident
softcap reciprocal denominator with `HALO_SOFTCAP_DEVICE_DENOM`. It enables batched
short-sequence FlexAttention at `S >= sliding_window` for `B > 1` and `S > 128`.

The supplied official V6 run on 2× NVIDIA H200 reports `1.4580× / +45.80%`, from
`4922.5` to `7176.9 tokens/s/GPU`; all `5/5` fitting points exceed noise and none regresses.
All seven comparator checks pass across three repeats, with `627/627` optimizer update
records. Sequences 8k, 16k and 32k do not fit on either side. The full comparator took
`4062.2` seconds (`67.7` minutes). Separate base comparisons report V3 `1.2544×`,
V4 `1.2517×`, V5 `1.3246×` and V6 `1.4580×`; these do not isolate incremental gains.

## Best-use tracks

Best-use tracks: Modal (`modal`). Modal hosted CPU-16 preparation and 2× H200 verification
with pinned bundles, Volume v2 persistence and parity gates. V6 app
`ap-i6Hi5yhnQByUOKjox0DQKG` produced the supplied receipts. The frozen account snapshot
at 2026-12-05 20:55 CST reports `$174.73` metered and `$0.00` billed after credits and
allowances; those are account totals. Robotics PPU training did not run on Modal.

## Reproduction and receipts

`python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep2 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`

The [qualification](opt_gemma_gpu/QUALIFICATION.md) links the official report, result,
full summary, extracted validation record and hashes. The non-`competition/` tree is
byte-identical to the measured V6 commit. The merge preserves V5 code `e7df5335` and
fallback package `84854952` in ancestry. The full-sweep command still needs a verified
clean, anonymous single-point judge rerun within the 30-minute budget.

## Reused work and remaining gates

The manifest credits Halo, Gemma 4, Triton, Liger Kernel and Cut Cross-Entropy, and records
Antigravity / gemini-4-neon and T3 Code / Codex / gpt-6-astra as agents.
`final_review: false` remains. The public fork, writeup, partner demo URL, optional video
and final owner authorization are pending. Packaging launched zero GPU jobs.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @marcozzxx810, 2026-12-02.
- The participant confirmed installation of the Halo Competition App on the private copy with only that repository selected, the cutoff and public submission requirements, how App snapshots record work, and the team limit.

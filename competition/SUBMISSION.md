# Submission

Track: `opt-gemma`; category: `sft-step-time`; Team lead: @marcozzxx810.
The target is `google/gemma-4-26B-A4B-it` on row `gemma4-26b-a4b-sft-ep2`.
The private branch is `opt-gemma-gpu`; the public final branch is pending.
The measured V4 code commit is `2a4d82189fad26429b7e747cd33e208c470f5d0a` and the base is `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

## Method and measured result

V4 builds on V3's batched Gemma 4 MoE, wide-head attention and softcap cross-entropy.
SM90 multi-tensor `AdamWBF16` uses reusable pinned staging slabs. A cached expert gradient
sweep, early softcap CE denominator resolution and coalesced sliding-mask metadata remove
repeated host work while retaining the numerical operations. FA3 sliding remains opt-in;
the default FSDP unit has two layers and explicit forward prefetch remains off.

The supplied official run on 2× NVIDIA H200 reports `1.2517× (+25.17%)` judged gain,
from `4722.3` to `5910.7 tokens/s/GPU`. The raw geomean over five fitting points is
`1.2730×`. All five fitting points are faster than base, with zero throughput regressions;
three points are outside noise and the other two count as `1.0` in the judged gain.
All seven comparator checks pass across three repeats, with matching `627/627` optimizer
update records. Sequences 8k, 16k and 32k do not fit on either side.

The full comparator took `4327.4` seconds, recorded as `72.1` minutes in the manifest.
It reports an unchanged benchmark kit and an unchanged measured checkout. These are
aggregate V4-versus-base measurements; they do not isolate V4's gain over V3.

## Reproduction and receipts

`python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep2 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`

The [qualification](opt_gemma_gpu/QUALIFICATION.md) links the verbatim
[report](opt_gemma_gpu/official_h200_report.txt), complete
[result JSON](opt_gemma_gpu/official_h200_result.json), condensed
[validation receipt](opt_gemma_gpu/official_h200_validation.json), and
[source hashes](opt_gemma_gpu/source_receipt.json).

## Reused work and remaining gates

The manifest credits Halo, Gemma 4, Triton, Liger Kernel and Cut Cross-Entropy.
It records Antigravity / gemini-4-neon and T3 Code / Codex / gpt-6-astra as agents.
The supplied V4 summary records passing ruff and docs-link checks; it contains no
separate GPU unit-test receipt. Prior qualification receipts remain in Git history.
`final_review: false` and `writeup: ""` remain pending owner authorization and a public
Hugging Face Space writeup URL. The public fork and final branch are also pending.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @marcozzxx810, 2026-12-02.
- The participant confirmed installation of the Halo Competition App on the private copy with only that repository selected, the cutoff and public submission requirements, how App snapshots record work, and the team limit.

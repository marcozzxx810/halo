# Gemma 4 GPU development qualification

These compact receipts transcribe supplied reports, with report and module
SHA256 provenance. No GPU benchmark was rerun during branch packaging. Hardware:
1x NVIDIA L20Y, Hopper SM90, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
NVIDIA L20Y is outside `H100 | H200 | B200 | B300 | RTX 6000 PRO`.
`final_review: false`; `formal_eligible: false`.

## Measured coverage

- [Microbenchmarks](microbench_receipt.json): `D=512`, shared K/V 1.02x..2.77x
  across 2k..32k, with 356 TFLOPS forward at 32k; distinct K/V 1.12x..2.42x
  across 4k..32k. Distinct K/V at 2k is slower, so dispatch keeps the stock path.
- In-place softcap CE: 1.04x..1.24x versus eager at 2k..8k; 1.11x..6.70x
  versus Liger at 2k..16k. At 32k it is 0.79x versus Liger, which is faster.
  Allocation stays 16.5..16.8 GiB through 32k, exceeding eager by 1 GiB at 2k;
  eager OOMs at 16k and 32k.
- [E2E SFT](e2e_receipt.json), `google/gemma-4-E4B-it`: Full SFT 1.020x at 1k,
  1.002x at 2k and 1.022x at 4k; 8k fits on head only. LoRA 1.021x..1.192x,
  saves 29.74 GiB at 8k; 16k and 32k fit on head only. Batch 1, bf16,
  gradient checkpointing, identical seeds and synthetic token batches.
- The supplied integration run passed 19/19 runnable
  `tests/gpu/kernels/test_sdpa_flex_sliding.py` tests; two other cases had fixture
  setup errors from an uncached non-Gemma Hub model. This was not a clean full-suite run.

The receipts retain every table point and reported loss/gradient difference.
The E2E run used its launcher head patch; this branch installs the supplied
post-load wrapper. [Source hashes](source_receipt.json) identify the packaged
modules. Optional imports and lint formatting preserve the kernel algorithms;
GPU execution of this exact packaged integration remains pending.

## Formal gates

Run the unmodified `compare.py` row `gemma4-26b-a4b-sft-ep2` on eligible 2x H200
with the pinned base and head in one job, the required sequence/batch sweep and
at least three repeats per side. Preserve its complete report, loss checks,
OOMs and slowdowns. Confirm clean public-image reproduction and the time budget.
A public writeup URL, public final branch and explicit user authorization are
required before final review. No field claims L20Y is H100 or H200, and no formal
result is filled from the synthetic E4B or kernel benchmarks. Raw multi-MB logs
remain outside the branch; receipt source paths identify their owned provenance.

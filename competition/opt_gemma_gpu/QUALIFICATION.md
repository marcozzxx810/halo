# Gemma 4 V4 official H200 qualification

The supplied official `compare.py` run measures `2a4d82189fad26429b7e747cd33e208c470f5d0a` against `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
on 2× NVIDIA H200 for `gemma4-26b-a4b-sft-ep2`. The report records `1.2517× (+25.17%)`
judged gain and `4722.3` to `5910.7 tokens/s/GPU`. The raw five-point geomean is `1.2730×`,
computed from the unrounded median rates in the result JSON.

All five fitting points have higher median throughput than base and none regresses.
Three points exceed the comparator's noise margin; two are counted as `1.0`.
All seven checks pass across three repeats with seed `42` and `25` steps.
The optimizer update record matches at `627/627` for each fitting point.
Sequences 8k, 16k and 32k do not fit on either side. The manifest preserves the exact
result block, including the separate 4k fixed-batch and largest-batch labels for the
same measured point; the geomean uses five unique fitting points.

The hardware receipt lists two H200 GPUs with `143771 MiB` each, driver `620.70.06`
and SM90. The result lists torch `2.11.0+cu130` and transformers `5.24.1`.
The full comparator takes `4327.4` seconds across `65` launches, rounded to
`72.1` minutes in the manifest. It reports `kit_modified: false`,
`head_changed_during_run: false`, a clean measured head and no missing points.

## Receipts

- [Official report](official_h200_report.txt) is copied byte-for-byte from `report.txt`.
- [Official result](official_h200_result.json) is copied byte-for-byte from `result.json`.
- [Validation receipt](official_h200_validation.json) retains the official summary's
  return codes, gate failures, device information and container check results. Its
  derived section labels the raw geomean and throughput counts computed from the result.
- [Source receipt](source_receipt.json) records SHA-256 hashes of the supplied report,
  result, full summary, implementation report, bundle and validator.

The supplied V4 container summary records passing ruff check, ruff format and docs-link
checks. It contains no separate GPU unit-test results. Packaging runs no GPU jobs.
V3's development and official receipts remain available at `883e81eb7e6bb609b8e36b608cef150cc148b116` in Git history.

## Scope

The measured stack adds staged SM90 multi-tensor `AdamWBF16`, cached expert-gradient
membership, early softcap CE denominator resolution and coalesced sliding-mask metadata
to V3's batched Gemma 4 MoE, wide-head attention and softcap CE. No individual speedup is
attributed to these changes because this receipt compares the combined stack with base.
Larger FSDP units and explicit prefetch remain optional settings.

This private draft keeps `final_review: false` and `writeup: ""`. A public writeup,
public fork and owner authorization remain pending before formal submission.

# Gemma 4 V5 official H200 qualification

The supplied official compare.py run reports `1.3246× / +32.46%` judged gain on
2× NVIDIA H200 for `gemma4-26b-a4b-sft-ep2`, from `4777.4` to `6328.1 tokens/s/GPU`.
It measures `e7df53350a12ba004637204e458dad3fa6d939e2` against `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.
The raw five-point geomean is `1.3415×`, derived from unrounded median rates.
All five fitting points are faster than base with zero throughput regressions;
four exceed the noise margin and the 2k batch-1 point counts as `1.0`.

All seven comparator checks pass across three repeats, seed 42 and 25 steps:
finite_loss, batch_digests, order, data, step1_loss, loss_band and loss_mean.
The optimizer update record matches at `627/627` for each fitting point.
Sequences 8k, 16k and 32k do not fit on either side. The manifest preserves the
report's exact result block, including the two labels for the same 4k batch-1 point;
the geomean uses five unique fitting points.

The hardware receipt lists two H200 GPUs with `143771 MiB` each, driver `620.70.06`
and SM90; torch is `2.11.0+cu130` and transformers is `5.24.1`.
The comparator took `4061.2` seconds across 65 launches, rounded to `67.7` minutes.
It reports `kit_modified: false`, `head_changed_during_run: false`, no missing points,
and passing gate, run and report return codes. The supplied Modal app identifier is
`ap-10meCnAIRjZXiofQPaThZ3`.

## Receipts and parity

- [Official report](official_h200_report.txt) is a byte-for-byte copy of report.txt.
- [Official result](official_h200_result.json) is a byte-for-byte copy of result.json.
- [Official validation](official_h200_validation.json) is the full byte-for-byte
  official_v5_summary.json, including all recorded container validation results.
- [Stage 1 summary](stage1_summary.json) is copied byte-for-byte from stage1_summary.json.
- [Source receipt](source_receipt.json) records input and artifact hashes, the immutable
  measured SHA, the copy mapping and separately labeled derived arithmetic.

Stage 1 reports 201 CPU tests and 1107 subtests passed. SM90 V5 bitwise parity,
SM90 multi-tensor/staging parity, early/late softcap denominator parity and fused
two-GPU AdamW checks pass. Five new batched FlexAttention tests pass.
The separate broader FlexAttention suite returns rc=1 with 20 passes and two setup
errors; both original summaries retain that result. The required stage1_failed list
is empty. Passing comparator checks do not imply that this broader suite fully passed.

## Method and progression

V3's batched Gemma 4 MoE, wide-head attention and softcap CE stack reports `1.2544×`
judged gain with one of five points outside noise. V4's staged SM90 AdamWBF16,
cached gradient membership, early softcap denominator and mask metadata report
`1.2517×` with three outside noise. V5 adds deferred expert gradient division,
cached optimizer tables, the SM90 register policy and batched FlexAttention;
its judged gain is `1.3246×` with four outside noise. Each compares the aggregate
stack with competition base in a separate run, without an incremental ablation.
V3 receipts remain at `883e81eb7e6bb609b8e36b608cef150cc148b116`; V4 receipts remain
at `160ff229d572eae677ecf5547b9bdb1557c8d667` in Git history.

## Draft status

Modal is named in partner_tracks for CPU preparation and H200 verification. Robotics
PPU training did NOT run on Modal. Public writeup/demo URLs remain empty, as does the
optional video URL. `final_review` remains false. The inherited run.command records
the full sweep; a clean, anonymous single-point judge rerun within the 30-minute budget
still needs verification. The 67.7-minute sweep is not that verification.
Packaging launched no GPU jobs and made no public submission.

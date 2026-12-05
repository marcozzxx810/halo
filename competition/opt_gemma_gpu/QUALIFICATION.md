# Gemma 4 V6 official H200 qualification

The supplied official compare.py run reports `1.4580× / +45.80%` on 2× NVIDIA H200
for `gemma4-26b-a4b-sft-ep2`, from `4922.5` to `7176.9 tokens/s/GPU`.
It measures `0d978a265acb3d25ecfdd8de9d5efce1201d5fa7` against
`db5cca3f2f529557a50dc9c76d116469dfbbdb32`. All five fitting points exceed the
noise margin, so the judged and raw five-point geomeans are both `1.4580×`.

All seven comparator checks pass across three repeats, seed 42 and 25 steps:
finite_loss, batch_digests, order, data, step1_loss, loss_band and loss_mean.
Each fitting point is faster than base and its optimizer update record matches at
`627/627`. Sequences 8k, 16k and 32k do not fit on either side. The manifest preserves
the exact result block, including both labels for the same 4k batch-1 point;
the geomean uses five unique fitting points.

The hardware receipt lists two H200 GPUs with `143771 MiB` each, driver `620.70.06`
and SM90. It records torch `2.11.0+cu130`, CUDA `13.0`, NGC PyTorch `26.03` and
transformers `5.24.1`. The comparator took `4062.2` seconds across 65 launches,
rounded to `67.7` minutes. The result records `kit_modified: false`,
`head_changed_during_run: false`, a clean measured head and no missing points.
The supplied Modal app identifier is `ap-i6Hi5yhnQByUOKjox0DQKG`.

## Receipts and validation

- [Official report](official_h200_report.txt) is a byte-for-byte copy of report.txt.
- [Official result](official_h200_result.json) is a byte-for-byte copy of result.json.
- [Official validation](official_h200_validation.json) is the complete byte-for-byte
  official_v6_summary.json, including its embedded result and container validation logs.
- [Stage 1 summary](stage1_summary.json) extracts the V6 summary's validation fields.
  No separate V6 Stage 1 file was supplied; its provenance is explicit in the artifact.
- [Source receipt](source_receipt.json) records hashes, the immutable measured SHA,
  merge parents, derived arithmetic and the frozen billing snapshot's scope.

The official container receipt records 134 CPU tests and 1059 subtests passed, with
14 warnings. Two-rank Gloo smoke, early/late softcap CE parity, the full SDPA/FlexAttention
suite and SM90 V5 bitwise AdamW parity all return zero. Ruff, formatting and docs links
also pass. All eight validation return codes and the gate, run and report return codes
are zero, with an empty gate failure list. The V5 broader-suite setup errors remain in
its historical receipt; the V6 full-suite receipt records a pass. These are supplied
GPU results; packaging performs only CPU checks.

## Method and history

V3 introduced batched Gemma 4 MoE, wide-head attention and softcap CE. V4 added staged
SM90 multi-tensor AdamWBF16, cached gradient membership, early softcap denominator
resolution and mask metadata. V5 added deferred expert gradient division, cached
optimizer tables, the SM90 register policy and batched FlexAttention.

V6's `HALO_CPU_CONTROL_COLLECTIVES` selects a cached world-spanning Gloo group for
CPU-resident control values in gradient-presence agreement, DeepEP capacity resolution,
rank maxima and scalar world sums. Sub-world groups and unavailable Gloo retain the
original backend. `HALO_SOFTCAP_DEVICE_DENOM` computes the reciprocal on-device in
float64, casts it to float32 and supplies a device pointer to the fused softcap kernel,
avoiding the denominator's host synchronization. These two flags default on and are
rank-uniform. Batched FlexAttention accepts `S >= sliding_window` for `B > 1` with
`S > 128` under `HALO_BATCHED_FLEX_SLIDING`; batch one keeps the strict length gate.

Separate official base comparisons report V3 `1.2544×` with `1/5` outside noise,
V4 `1.2517×` with `3/5`, V5 `1.3246×` with `4/5`, and V6 `1.4580×` with `5/5`.
They compare each aggregate stack with competition base, without incremental ablations.
V3 receipts remain at `883e81eb7e6bb609b8e36b608cef150cc148b116`, V4 at
`160ff229d572eae677ecf5547b9bdb1557c8d667`, and V5 at
`84854952b83a23f5050a75dd90f015273fb3db40`.

The merge has V5 fallback `84854952b83a23f5050a75dd90f015273fb3db40` and verbatim
measured V6 `0d978a265acb3d25ecfdd8de9d5efce1201d5fa7` as direct parents. Their common
parent is measured V5 `e7df53350a12ba004637204e458dad3fa6d939e2`. Every file outside
`competition/` is byte-identical to measured V6; the benchmark kit matches competition base.

## Platforms used and reproduction

Modal is the named Best-use platform for CPU-16 preparation, pinned bundles, Volume v2
asset/checkpoint persistence and H200 verification. The frozen account snapshot at
2026-12-05 20:55 CST reports `$174.73` metered and `$0.00` billed after credits and
allowances. It does not isolate V6's cost. Robotics PPU training did not run on Modal.
The model revision is `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`; the reference config
uses `HuggingFaceH4/ultrachat_200k`, subset `train_sft`. The result includes canonical
data hashes, per-launch rates, memory, loss checks and the runtime versions above.

The manifest's command runs the three-repeat reference sweep against the pinned base.
The 67.7-minute sweep does not verify a clean, anonymous single-point judge command
within the 30-minute budget. Cold-cache acquisition remains unverified here.
The public writeup and partner demo URLs remain empty, as does the optional video URL;
`final_review` remains false. Packaging makes no public submission.

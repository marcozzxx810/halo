# Gemma 4 GPU Official 2x H200 Result & Development Qualification

Measured code commit: `9cfd727a2f719a54292031dbe40524033796ef07` (base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`).
Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
Status: `final_review: false`, `formal_eligible: false` (pending public writeup URL, public fork
via `competition/setup.sh`, and explicit owner authorization).

## Official 2x NVIDIA H200 Comparator Result (`gemma4-26b-a4b-sft-ep2`)

Run command (unmodified reference kit, `kit_modified: false`, `head_changed_during_run: false`):
`python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep2 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`

- Hardware: `2x NVIDIA H200` (`143,771 MiB` each, SM90, driver `620.70.06`, `torch 2.11.0+cu130`, `transformers 5.24.1`).
- Wall time: `5,335.5 s` (`88.9 min`, warm-cache model/dataset volumes, `65` launches, `seed: 42`, `repeats: 3`).
- Overall geometric mean (5 fitting points): **`1.2544x (+25.44%)`** — **`3,949.9 -> 4,954.7 tokens/s/GPU`**.
- All 7 checks PASS on every repeat: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean` (plus `627/627` exact optimizer step parity).

| Point | Base tok/s/GPU | Head tok/s/GPU | Counted speedup | Base GiB | Head GiB | Status |
|---|---:|---:|---:|---:|---:|---|
| `seq 1k, batch 1` | 2,190.0 | 2,245.8 | 1.000x | 101.7 | 100.4 | PASS (within noise) |
| **`seq 1k, batch 6` (max)** | **2,471.7** | **7,676.3** | **3.106x** | **135.4** | **125.9** | **PASS (`-9.5 GiB`)** |
| `seq 2k, batch 1` | 4,172.2 | 4,261.3 | 1.000x | 101.8 | 100.4 | PASS (within noise) |
| `seq 2k, batch 2` (max) | 6,551.3 | 6,232.4 | 1.000x | 117.9 | 112.5 | PASS (within noise, `-5.4 GiB`) |
| `seq 4k, batch 1` (max) | 6,498.2 | 6,356.1 | 1.000x | 121.8 | 117.4 | PASS (within noise, `-4.4 GiB`) |
| `seq 8k / 16k / 32k` | - | - | - | - | - | Does not fit on base and head |

Official receipts:
- [Official H200 report](official_h200_report.txt) (verbatim `compare.py report` output + `RESULT BLOCK`)
- [Official H200 result JSON](official_h200_result.json) (complete `compare.py run` JSON)
- [Official H200 container validation](official_h200_validation.json) (`ruff`, docs links, stdlib conventions, `42/42` new CPU tests, `19/19` runnable GPU sliding tests + 2 upstream fixture errors)

## Supplementary Development Qualification (`1x NVIDIA L20Y`, non-enum)

Preserved prior SM90 development receipts (never used to fill formal `submission.yaml` results):

- [Microbenchmarks](microbench_receipt.json): `D=512`, shared K/V `1.02x..2.77x` across `2k..32k`
  (`356 TFLOPS` forward at `32k`); distinct K/V `1.12x..2.42x` across `4k..32k`. In-place softcap
  CE `1.04x..1.24x` vs eager at `2k..8k`; `1.11x..6.70x` vs Liger at `2k..16k` (`0.79x` vs Liger at
  `32k`); flat `16.5..16.8 GiB` through `32k` (eager OOMs at `16k` and `32k`).
- [E2E SFT](e2e_receipt.json) (`google/gemma-4-E4B-it`, synthetic batches): Full SFT `1.020x` at
  `1k`, `1.002x` at `2k`, `1.022x` at `4k` (`8k` fits on head only); LoRA SFT `1.021x..1.192x` at
  `1k..8k`, saving `29.74 GiB` at `8k` (`16k` and `32k` fit on head only).
- [Initial module hashes](source_receipt.json) from Commit 1 packaging.

## Remaining Publication Gates

Public writeup URL (`writeup`), public fork creation via `competition/setup.sh`, and explicit owner
authorization before flipping `final_review: true`. Raw multi-MB logs stay outside this repository.

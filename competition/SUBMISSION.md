# Submission

Track: `opt-gemma`; category: `sft-step-time`; Team lead: @marcozzxx810.  
Model: `google/gemma-4-26B-A4B-it` (`4d7ae4984b7db7de8f8457170b3f1a419ee76d52`); row: `gemma4-26b-a4b-sft-ep2`.  
Public fork & final branch: `https://github.com/marcozzxx810/halo`, branch `opt-gemma-gpu`.  
Public writeup: `https://huggingface.co/spaces/marcozzxx810/halo-opt-gemma-v6-writeup`.  
Measured V6 commit: `0d978a265acb3d25ecfdd8de9d5efce1201d5fa7`; base: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

## Method and result

On 2× NVIDIA H200, our 16-file optimization stack (`+3,026 / −198` lines total; `+122 / −30` production lines in the final V6 increment; `0`-byte reference-kit diff) delivers a **`1.4580× (+45.80%)` geometric-mean speedup** (`4,922.5 → 7,176.9 tok/s/GPU`) on Gemma 4 26B-A4B SFT while saving `1.36–9.72 GiB` peak memory with zero regressions. The flagship gain is **`3.959×` at `1024×6`** (`2,787.6 → 11,036.7 tok/s/GPU`)—eliminating the SM80 CUTLASS fallback and host-GPU syncs that previously capped base `B=6` below `B=1` (`3,084.1`) and unlocking `3.05×` batch scaling—while accelerating the other four fitting shapes by `+9.4%` to `+17.3%` (`1.1358×` geomean):

- **CPU/Gloo control collectives (`HALO_CPU_CONTROL_COLLECTIVES`)** move tiny world control reductions off NCCL onto a cached Gloo group (combining with the stack to cut scoped in-step host syncs `11 → 1`).
- **Device-resident softcap CE reciprocal (`HALO_SOFTCAP_DEVICE_DENOM`)** computes the `fp64 → fp32` denominator reciprocal on device inside the fused bf16 softcap CE kernel, eliminating the forward `.item()` stall.
- **Batched FlexAttention at `S ≥ sliding_window` (`HALO_BATCHED_FLEX_SLIDING`)** routes eligible `B > 1` masked sliding-window calls away from the SM80 CUTLASS fallback while keeping `B == 1` at `S == sliding_window` on exact SDPA.
- **Systems foundations:** fused bf16 softcap CE, wide-head SM90+ Triton attention (`head_dim=512`, `S ≥ 2048`), SM90 multi-tensor `AdamWBF16` with cached tables and event-fenced staging, and deferred exact power-of-two expert gradient scaling.

Official unmodified `compare.py` on 2× NVIDIA H200 reports **`1.4580× (+45.80%)`** (`4,922.5 → 7,176.9 tok/s/GPU`; **`1.1358× / +13.58%`** excluding `1024×6`), with `5/5` fitting points outside noise, `0` regressions, `1.36–9.72 GiB` peak memory saved, and **the slowest head repeat beating the fastest base repeat on every fitting shape**. All 7/7 checks pass across 3 interleaved repeats (steps 2–25 mean-loss deltas `<0.83%`; `627/627` step-level update records matched). At `1024×6`, `step1_loss` shifts `−0.083%` and `gn1` shifts `−8.18%` (`762.35 → 700.01`, outside base's `757.26–770.59` range, reproduced by the batched-Flex probe; recipe clips gradients at `1.0` and steps 2–25 mean loss shifts `−0.120%` vs `1.155%` allowance). Contexts `8k/16k/32k` OOM on both sides. Separate interleaved base comparisons show steady progression: V3 `1.2544×` (1/5), V4 `1.2517×` (3/5), V5 `1.3246×` (4/5), V6 `1.4580×` (5/5).

## Best-use tracks

Best-use tracks: **Modal (`modal`)**. Modal hosted elastic on-demand 2× NVIDIA H200 qualification inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with Volume v2 caching, gVisor port-range configuration (`32768 60999`), `retries=0`, and hard timeout guardrails: all four official V3–V6 H200 sweeps (V6 app `ap-i6Hi5yhnQByUOKjox0DQKG`, `4,062.2 s` wall, `$18.67` metered), Dec 6 read-only `/cache` parity screening (`$0.21` kernel gate `ap-QpaptKjK7nFZ50gIFOiQca` + `$1.96` 14-step training screen `ap-Mvizh1JrCZoLh5EGwdOu0y` catching an `−89.1%` `gn1` collapse in a `3.532×` softmax rewrite before full-sweep promotion), bounded timeout enforcement (`ap-9Gxuk5QpbnrIyDyuHOzHmv`, `5,509 s` cap), and supporting CPU-16 data-prep qualification (`ap-dMC7GiidJljNIwgpw6KZ0M`, `$0.31`, separate branch). A runnable Modal single-point launcher is included at [modal_repro.py](opt_gemma_gpu/modal_repro.py).

## Reproduction and receipts

Single-point judge command (run in base and head checkouts with separate scratch roots, verify matching `batch_digests_sha256`; read a second invocation for steady-state compiled rate):
```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 1024x6
```

Full 3-repeat reference sweep (matches the `4,062.2 s` / `67.7 min` official receipt) and Modal launcher:
```bash
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep2 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3
modal run competition/opt_gemma_gpu/modal_repro.py --point 1024x6
```

[QUALIFICATION.md](opt_gemma_gpu/QUALIFICATION.md) links the official report, result JSON, validation record, and hashes. Every file outside `competition/` is byte-identical to measured commit `0d978a265acb3d25ecfdd8de9d5efce1201d5fa7` (`0`-byte diff in `scripts/benchmarks/reference/`).

## Reused work and limits

Credits White Circle Halo 1.3.0, Google Gemma 4 (`4d7ae498...`), HuggingFaceH4 UltraChat (`8049631c...`), PyTorch `2.11.0+cu130`, CUDA `13.0`, Transformers `5.24.1`, Triton `3.6.0`, and Liger Kernel / Apple Cut Cross-Entropy (survey references only); coding agents: Antigravity (`gemini-4-neon`) and T3 Code / Codex (`gpt-6-astra`), with 17 secret-scanned milestone trajectory records in [trajectories.tar.gz](opt_gemma_gpu/trajectories.tar.gz) (multi-project harness raw session logs cannot be exported verbatim without mixing unrelated workspace state). Hosting: HuggingFace Spaces (`marcozzxx810/halo-opt-gemma-v6-writeup`). Limits: aggregate stack measurement without single-component ablations; `8k/16k/32k` OOM on both sides; `run.minutes` (`10.0`) is estimated pending a standalone cold-cache timing run.

## Acknowledgment

- Rules read and accepted by: @marcozzxx810, 2026-12-02.
- The participant confirmed installation of the Halo Competition App on the private copy and public fork, the cutoff and public submission requirements, how App snapshots record work, and the team limit.

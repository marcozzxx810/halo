# Submission

Track: `opt-gemma`; category: `sft-step-time`; Team lead: @marcozzxx810.
Target model: `google/gemma-4-26B-A4B-it`; reference row: `gemma4-26b-a4b-sft-ep2`.
Private branch: `opt-gemma-gpu` (measured code commit `9cfd727a2f719a54292031dbe40524033796ef07`);
public final branch pending. This independent GPU branch starts at `db5cca3f`; the separate
`opt-gemma` CPU branch remains unchanged at `3e7c7367`.

## Method and official 2x H200 result

Gemma 4 SFT training combines three targeted Hopper optimizations with exact loss parity:

1. **Chunked in-place bf16 softcap cross-entropy** (`halo/kernels/fused_softcap_ce.py`, wired via
   `halo/model_loading/liger/gemma4_softcap_head.py`): fuses softcap `30.0` log-softmax + CE backward
   in-place over `V=262,144` vocabulary in 2,048-token chunks with in-place bf16 `torch.addmm`
   weight-gradient accumulation, avoiding the multi-GiB fp32 logits and `dw` peaks that trigger
   CUDA allocator thrashing near VRAM capacity.
2. **Hopper SM90 wide-head causal attention (`D=512`)** (`halo/kernels/wide_head_attention.py`,
   wired via `halo/models/attention/sdpa_flex_sliding.py`): TMA + fused K/V gradients for shared
   K/V heads and split-D native-GQA Triton kernels for distinct K/V heads past the matmul budget,
   plus cached `triu` causal mask and in-place `masked_fill_` for shorter global attention.
3. **Exact Gemma 4 MoE loss-parity guard**: `HALO_FA3_SLIDING` defaults to `False` (opt-in) so
   sliding-window layers retain stock FlexAttention reduction order and satisfy all comparator
   `step1_loss`, `loss_band`, and `loss_mean` gates across every repeat.

Unmodified official `scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep2 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`
on **2x NVIDIA H200** in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`rc_run=0`, `rc_report=0`,
`kit_modified=false`, `head_changed_during_run=false`, wall time `5,335.5 s` / `88.9 min`):

- **Overall geometric-mean gain:** **`1.2544x (+25.44%)`** — **`3,949.9 -> 4,954.7 tokens/s/GPU`**
- **`seq 1k, batch 6` (max batch):** **`2,471.7 -> 7,676.3 tokens/s/GPU` (`3.106x / +210.6%`)**,
  peak allocated VRAM **`135.4 -> 125.9 GiB` (`-9.5 GiB`)**
- **`seq 1k b1`, `seq 2k b1/b2`, `seq 4k b1`:** within noise (counted as `1.000x`), saving
  `1.3..5.4 GiB` peak VRAM; `seq 8k/16k/32k` do not fit on base or head.
- **All 7 official checks PASS on every repeat:** `finite_loss`, `batch_digests`, `order`, `data`,
  `step1_loss`, `loss_band`, `loss_mean` (`627/627` optimizer steps matched).

See the [qualification and official H200 summary](opt_gemma_gpu/QUALIFICATION.md), verbatim
[official H200 report](opt_gemma_gpu/official_h200_report.txt),
[official H200 result JSON](opt_gemma_gpu/official_h200_result.json), and
[container validation receipt](opt_gemma_gpu/official_h200_validation.json).

## Reproduction and remaining publication gates

Official command:
`python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep2 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`
inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 2x NVIDIA H200 (with
`sysctl -w net.ipv4.ip_local_port_range="32768 60999"` in container environments that restrict
ephemeral ports). Code commit `9cfd727a` passed `ruff check`, `ruff format --check`, docs link
checks, `tests/cpu/conventions/test_hosted_conventions_are_stdlib.py` (5 passed), new CPU unit
tests (`42 passed, 0 failed`), and `tests/gpu/kernels/test_sdpa_flex_sliding.py` (`19 passed,
0 failed`, same 2 upstream missing-fixture setup errors as stock).

Remaining gates before formal submission: public writeup URL (`writeup`), public fork creation via
`competition/setup.sh`, and explicit owner authorization before setting `final_review: true`.
`final_review: false` and `formal_eligible: false` remain unchanged on this private branch.

## Reused work and limits

The manifest lists Halo, Gemma 4, Triton, and the Liger / Cut Cross-Entropy references.
Agents: Antigravity / gemini-4-neon and T3 Code / Codex / gpt-6-astra. Best-use tracks: none.
Warm-cache `compare.py run` wall time was `88.9 min`; no Blackwell validation was run.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @marcozzxx810, 2026-12-02.
- The participant confirmed installation of the Halo Competition App on the private copy with only that repository selected, the cutoff and public submission requirements, how App snapshots record work, and the team limit.

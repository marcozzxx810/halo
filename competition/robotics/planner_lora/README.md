# Planner-LoRA (`ft-gemma`) — Portable Submission Package

Language-only LoRA fine-tuning of `google/gemma-4-E4B-it` (`r=128, alpha=256`, 516 LLM tensors, 0 vision/projector/audio tensors, 210 steps) inside unmodified Halo `hopper-1.3.0` (`public.ecr.aws/whitecircle/halo@sha256:aaeab65b...`).

Built on **TOWER** (*"TOWER: Benchmarking Bimanual Manipulation across Simulation and Reality"*, Mak et al., 2026, [tower-benchmark.com](https://tower-benchmark.com/)).

## Contents

- `audio_eager_hook.py` — Non-invasive runtime patch routing Gemma 4 E4B audio attention to `eager` while text/vision stay on `sdpa` (0 edits to Halo core files).
- `train_planner_lora.py` — Torchrun rank entrypoint that installs `audio_eager_hook` and executes stock `scripts/training/distillation/self_distill.py`.
- `llm_only_public.yaml` — Exact 210-step completion-masked pure-SFT config (`reference_kl_coef=0.0`, `sdpg_beta_base=0.0`, `report_to=none`, `seed=42`).
- `build_dataset.py` — Deterministic dataset builder converting 138 simulated TOWER episodes into 1,110 training / 130 validation tool-calling rows.
- `eval_offline/` — Zero-`cv2` portable 3-seed `OFFLINE-8turn-v1.2` evaluator (`run_eval.py`, `rua_offline_eval.py`, `compare_offline_eval.py`).
- `EVIDENCE_SUMMARY.json` — Verified SHA-256 digests and benchmark metrics for both the official Halo 1.3.0 8×H200 checkpoint (`e3e475a7…`) and the real-robot evaluated checkpoint (`093A`, `a357ccf4…`).

## Quick Reproduction (Stock Halo 1.3.0 Container)

```bash
# 1. Full 210-step training on 8x H200 (~14.3 min)
torchrun --nproc_per_node=8 competition/robotics/planner_lora/train_planner_lora.py \
  --config competition/robotics/planner_lora/llm_only_public.yaml \
  --report_to none

# 2. Portable 3-seed paired evaluation (36 held-out 8-turn episodes, Base vs. FT)
python3 -B competition/robotics/planner_lora/eval_offline/run_eval.py \
  --base-model google/gemma-4-E4B-it \
  --adapter marcozzxx810/halo-gemma4-e4b-planner-lora \
  --eval-data marcozzxx810/halo-gemma4-planner-lora-eval-data \
  --paired \
  --output outputs/eval_offline_3seed
```

## Public Submission Artifacts

- **Official Halo 1.3.0 `8×H200` LoRA Checkpoint (`e3e475a7`):** https://huggingface.co/marcozzxx810/halo-gemma4-e4b-planner-lora
- **Training Dataset (138 sim episodes, 0 real demos):** https://huggingface.co/datasets/marcozzxx810/halo-gemma4-planner-lora-train-data
- **3-Seed Offline Evaluation Dataset:** https://huggingface.co/datasets/marcozzxx810/halo-gemma4-planner-lora-eval-data
- **Interactive Writeup Space:** https://huggingface.co/spaces/marcozzxx810/halo-gemma4-planner-lora-writeup

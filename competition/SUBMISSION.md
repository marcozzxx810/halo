# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-E4B-it
- Best-use tracks: modal
- Team lead: @marcozzxx810
- Branch of the public fork that holds the final code: `work`
- Interactive writeup: https://huggingface.co/spaces/marcozzxx810/halo-gemma4-planner-lora-writeup

## What changed and why

We fine-tuned only the language layers of `google/gemma-4-E4B-it` (`r=128, alpha=256`, 516 LoRA tensors, 0 vision/projector/audio tensors, 210 steps, completion-only SFT with `kl=0`) inside the unmodified public Halo `hopper-1.3.0` container (`audio_eager_hook.py` routes audio attention to `eager` at runtime with zero edits to Halo core files). Training used 138 simulated [TOWER](https://tower-benchmark.com/) Task 2-2 dual-arm episodes (1,110 tool-calling turns) and zero real-robot demonstrations. Untrained Gemma 4 already grasps 20/20 real blocks through modular vision-IK skills yet fails 9/10 dual-arm stacks by omitting `park_arm()` between transfers; a 1,537-token checklist prompt shifts errors into premature parks (2/10 real). Language-only LoRA locks in the `place -> park_arm -> second arm` sequence while keeping the vision encoder frozen so general ability does not drift.

## Result

- **Official Submitted Halo 1.3.0 8x H200 Checkpoint (`checkpoint-210`, SHA `e3e475a7…`, 14.3 min on Modal):**
  - **8-turn offline tool-decision accuracy (`OFFLINE-8turn-v1.2`, 3 seeds / 36 episodes / 288 turns):** Base `0.0%` (`0/36`) -> Ours **`100.0%` (`36/36`)**, `+100.0 pp` (`0.000 m` coord MAE, `0.000°` yaw MAE; seeds `202612051/052/053` each `100.0%`).
  - **General80 local retention check (80 questions):** Base `85.0%` (`68/80`) -> Ours **`85.0%` (`68/80`)**, `0/80` discordant items (`p=1.0`).
  - **Sealed blind Isaac Sim holdouts (`scenes 6–15`, 10 closed-loop scenes):** Common-valid **`7/9` (`77.8%`) vs. Base `1/9` (`11.1%`)**, `+66.7 pp` (`6:0`, McNemar `p=0.03125`); assigned **`8/10` (`80.0%`, `0%` ODR) vs. Base `1/10` (`10.0%`, seed 12 timeout)**, `+70.0 pp` (`7:0`, `p=0.0156`).
- **Paired Real Dual-Arm Hardware & Simulation Validation (same 210-step recipe, dev ckpt `093A`, SHA `a357ccf4…`):**
  - **Real hardware (10 paired layouts):** Base `10.0%` (`1/10`), Prompted `20.0%` (`2/10`), repaired π0.5 Joint-Delta `50.0%` (`5/10`, exploratory start pose), OpenWAM `60.0%` (`6/10`), Ours **`80.0%` (`8/10`, `0%` ODR, `10/10` `park_arm`)**.
  - **Clean non-reused diagnostic sim splits (Suite B 50 + D2 12 = 62 scenes):** Base `6.5%` (`4/62` asgn) -> Ours **`100.0%` (`62/62`)**. Released dev split Suite A (34 scenes): Base `5.9%` (`2/34`) -> Ours **`94.1%` (`32/34` asgn, `32/33` valid)**, tying OpenWAM (`32/34`).
  - **3-seed vision-freezing ablation (General80):** Frozen Vision `68/80` across all 3 seeds vs. Vision+LLM LoRA `65–67/80`; Text-Only Planner (sim-only) `69/80` and `32/34` sim at `-31.4%` compute.

## How to reproduce

```bash
# Train 210 steps inside stock Halo hopper-1.3.0 on 8x H200 (~14.3 min)
torchrun --nproc_per_node=8 competition/robotics/planner_lora/train_planner_lora.py --config competition/robotics/planner_lora/llm_only_public.yaml --report_to none

# Evaluate Base vs. Adapter across 3 seeds (36 held-out 8-turn episodes, 1x H200)
python3 -B competition/robotics/planner_lora/eval_offline/run_eval.py --base-model google/gemma-4-E4B-it --adapter marcozzxx810/halo-gemma4-e4b-planner-lora --eval-data marcozzxx810/halo-gemma4-planner-lora-eval-data --paired --output outputs/eval_offline_3seed
```

Requires 8x NVIDIA H200 (`14.3 min`) for full training and 1x H200 (`~8.5 min` smoke / 3-seed offline eval). See [competition/robotics/planner_lora/README.md](robotics/planner_lora/README.md) and [EVIDENCE_SUMMARY.json](robotics/planner_lora/EVIDENCE_SUMMARY.json).

## Platforms used

- **Modal (`modal` partner track):** Ran all unmodified Halo `hopper-1.3.0` (`sha256:aaeab65b…`) verification and full H200 training/reload — Stage 1 CPU check (`44.6s`, `~$0.006`), Stage 2 `1x H200` smoke & 516-tensor CPU reload (`$3.65` settled credits across 4 runs), Stage 3A `8x H200` full 210-step training (`14.3 min`, App `ap-e7pBdmDqCysmzzWNzqcs2z`, checkpoint `e3e475a7`), and Stage 3B `1x H200` reload & offline smoke (`8.5 min`, App `ap-fiq07YDqDAKSO8Giz2Un6f`; combined Stage 3 `~$10.20` estimated under `$24` cap).
- **Internal cluster & physical dual-arm bench:** Generated the 138 simulated TOWER episodes (Isaac Sim `6.1.0`), ran closed-loop simulation evaluations, and executed the 50-trial paired real-robot hardware benchmark (`a357ccf4`).
- **Hugging Face Hub & Spaces:** Hosts the public LoRA checkpoint (`marcozzxx810/halo-gemma4-e4b-planner-lora`), train/eval datasets, and zero-login interactive writeup Space (`marcozzxx810/halo-gemma4-planner-lora-writeup`).

## What it builds on

- **TOWER** (*"TOWER: Benchmarking Bimanual Manipulation across Simulation and Reality"*, Mak et al., 2026): [tower-benchmark.com](https://tower-benchmark.com/) · [GitHub](https://github.com/tower-benchmark/TOWER) (release `2026.11.1`, commit `dffb07b1`).
- [TOWER-SimData](https://huggingface.co/datasets/tower-benchmark/TOWER-SimData) demonstrations.
- [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) instruction model (rev `4ecc2ba6`).
- [OpenPI (π0.5)](https://github.com/Physical-Intelligence/openpi) and OpenWAM (45k evaluation baselines).
- LLM planning over modular robotic skills: SayCan (Ahn et al., 2022), Inner Monologue (Huang et al., 2022), Code as Policies (Liang et al., 2023), and ProgPrompt (Singh et al., 2023).

## Limits

Planner-LoRA plans over calibrated vision-IK primitives on one bimanual cross-stacking task family and cannot override unmodeled perception conflicts (Layout #03, `0/5` across all models) or low-level IK rejections (Layout #10) without counterfactual recovery data. The official submitted Halo 1.3.0 `8x H200` checkpoint (`e3e475a7`) and the real-robot development checkpoint (`a357ccf4`) are distinct SHA-256 artifacts trained with the identical 210-step recipe. Real-robot comparisons span 10 paired layouts per model (Wilson 95% CI `49–94%`; Holm-adjusted p-values inconclusive across 4 comparisons; π0.5 used its `sim12mix` start pose). General80 is an 80-item local retention check.

## Acknowledgment

- Rules read and accepted by: @marcozzxx810, 2026-12-02.
- The participant confirmed installation of the Halo Competition App on the private copy and public fork, the cutoff and public submission requirements, how App snapshots record work, and the team limit.

# History contract SFT experiment

Both training runs and the paired development comparison are complete. The evidence here covers one training seed per condition and development scenes only. Final competition result fields remain empty.

The experiment compares two history formats for direct dual-arm control by Gemma 4 E4B. B0 retains the earlier commanded-action history and phase labels. M1 separates commanded targets from measured state, removes phase completion labels, and retains rejected proposals. These edits form one intervention; this comparison cannot identify the effect of each field. Both conditions use the same expert demonstrations and 189 recovery labels checked with native inverse kinematics.

## Training evidence

Each condition started from the pretrained model and completed 650 updates at seed 42, with 10,400 ordered examples and 1,112,453 supervised action tokens. Each adapter has 518 tensors and 139,739,136 parameters. The runs used eight PPUs and the pinned Halo runtime available on the participant's cluster. That runtime has compatibility patches and has not qualified as the official competition image.

| Measured quantity | B0 | M1 |
|---|---:|---:|
| Attended training tokens | 26,073,471 | 29,799,143 |
| Supervised action tokens | 1,112,453 | 1,112,453 |
| Optimizer updates | 650 | 650 |

M1 uses 14.289129% more attended tokens. The comparison matches examples, images, action labels and updates; computational work differs. Masking prompt loss does not remove gradients through attention to the prompt.

[Training validation](contract-sft/training-validation.json) records the exact counters, adapter hashes, seven model-format checks and all six allocation costs. [Evidence pins](contract-sft/evidence-pins.json) identify both trainer states, cumulative metric logs and executed runtime recipes. The recipes preserve the original cluster paths and require relocation before another machine can use them.

The six allocations consumed 14.840445957714 PPU-hours, including interrupted and admission-stopped work. M1's cumulative cost was 7.597347159916 PPU-hours. Its interrupted predecessor had no saved optimizer checkpoint; the completed M1 run started fresh. At least 4,172,550 attended tokens from that interruption remain charged to the experiment.

## Physical evidence

[Complete pilot observations](contract-sft/pilot016-observations.csv) contain all twelve episodes. The primary comparison uses five paired scenes and ten block opportunities per condition. Scene 0 is a separate sanity check.

| Primary outcome | B0 | M1 |
|---|---:|---:|
| Grasps /10 | 0 | 3 |
| Stable placements /10 | 0 | 2 |
| Full-task successes /5 | 0 | 0 |

M1 meets the prespecified local improvement criterion. Its absolute result remains below the threshold for confirmation, so the frozen decision rule retains M1 for another exploratory stage. This comparison uses one training seed and development scenes; it does not establish generalization to untouched scenes or other training seeds.

[The combined resource ledger](contract-sft/pilot016-summary.json) retains both physical attempts: 2.561883679 GPU-hours, 7.611728377 CPU-core-hours and 1,336,619 model tokens. The first attempt stopped at its CPU budget; [its observations](contract-sft/pilot013-observations.csv) retain the missing scores. Recovery reused six complete episodes and ran only six missing slots. The interrupted scene 3 restarted from time zero, and its old 18 requests and 47,688 tokens remain charged separately.

M1 scene 3 has one grasp and one stable placement, with 1.0103 cm nominal-point error. Scene 4 also has one grasp and one placement, with 3.8170 cm error. The native placement rule measures supported geometry and ten seconds of stable dwell; its credit does not establish centimeter positioning accuracy. M1 scene 2 still produced 56 rejected IK proposals across 14 stationary hold chunks.

All twelve scored episodes have validated 601-frame videos. These three illustrate a completed placement, its paired baseline, and a failed M1 episode:

- [M1 scene 3](contract-sft/M1_seed3-rollout.mp4).
- [B0 scene 3](contract-sft/B0_seed3-rollout.mp4).
- [M1 scene 5](contract-sft/M1_seed5-rollout.mp4).

The full twelve-video archive remains local pending publication review. All scores, including failures, are in the observations table. Physics, controller, decoding and scorer remained fixed. Holdout scenes 6 through 15 remain untouched.

## Submission requirements still outstanding

Independent receipt-level review confirmed the paired results and retained M1 for exploration. The following [self-distillation experiment](SELF_DISTILL.md) is blocked before training. Training repetitions, general-capability regression checks, official-image reproduction and public artifact packaging are unfinished. These exploratory results do not establish a competition-qualified improvement.

Team lead: @marcozzxx810.

Platforms used: the participant's mozi_jenga PPU cluster for Halo training and jenga_sim RTX host for model inference and Isaac Sim evaluation. The method builds on [TOWER](https://github.com/tower-benchmark/TOWER), [TOWER-SimData](https://huggingface.co/datasets/tower-benchmark/TOWER-SimData) and [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it).

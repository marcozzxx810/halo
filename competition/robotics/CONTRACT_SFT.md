# History contract SFT experiment

Both training runs completed, but the paired physical comparison is incomplete. The evidence here covers one training seed per condition and development scenes only. Final competition result fields remain empty.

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

[Pilot013 observations](contract-sft/pilot013-observations.csv) contain every planned episode, including missing scores. The native Isaac Sim evaluation stopped at its CPU budget after six complete episodes. It used 3.999040373889 CPU-core-hours, 1.356813924794 GPU-hours and 764,161 model tokens. The partial M1 scene 3 and five unlaunched episodes remain unscored.

Only development scenes 1 and 2 have both conditions complete. Across their four block opportunities per condition, B0 has zero grasps and zero placements; M1 has one grasp and zero placements. Neither completes the task. The five-scene primary comparison remains missing.

Scene 0 is a separate sanity check. M1 received one grasp and one stable placement there, with 6.48 cm distance from the nominal destination point. The native placement rule measures supported geometry and a ten-second dwell, so that credit does not establish centimeter positioning accuracy. M1 scene 2 also produced 56 rejected IK proposals across 14 stationary hold chunks.

The accepted evaluation recovery runs only the six missing slots, using unchanged checkpoints, policy, decoding, physics and scorer. It preserves the interrupted scene's costs and begins that scene again from time zero. Holdout scenes 6 through 15 remain untouched.

## Submission requirements still outstanding

The remaining physical trials, independent decision review, training repetitions, general-capability regression checks, official-image reproduction and public artifact packaging are unfinished. These exploratory results do not establish a competition-qualified improvement.

Team lead: @marcozzxx810.

Platforms used: the participant's mozi_jenga PPU cluster for Halo training and jenga_sim RTX host for model inference and Isaac Sim evaluation. The method builds on [TOWER](https://github.com/tower-benchmark/TOWER), [TOWER-SimData](https://huggingface.co/datasets/tower-benchmark/TOWER-SimData) and [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it).

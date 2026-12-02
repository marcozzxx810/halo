# Archived checkpoint diagnostic

The tested history edits did not meet the frozen criterion for advancing to physical trials. This was an exploratory comparison on one previously inspected TOWER episode and one Gemma SFT-v3 checkpoint. It evaluated commands and native IK, with no training or simulator rollout.

The run used a 48 GB RTX 4090 on the participant's existing simulator host. Its 20 requests consumed 49,761 tokens and 85.45 seconds of wall time, including controls and model loading. All five evaluator controls passed, all six original request cells reproduced within the frozen tolerances, and the repeated request returned the same text. The archive retains an earlier receipt-serialization failure that made no model calls.

| History | Onset criterion | Mean onset Y in metres | Left Z in metres | Left jaw command in metres | IK escape |
|---|---:|---:|---:|---:|---:|
| Original | 0/2 | 0.06600 | 0.1510 | 0.0000 | 0/1 |
| Remove phase labels | 0/2 | 0.02150 | 0.1510 | 0.0000 | 0/1 |
| Observed-history heuristic | 0/2 | -0.01485 | 0.0861 | 0.0000 | 0/1 |

Longer three-turn history also failed the IK escape check. The observed-history condition changed several fields together and may differ from the training distribution. Its lower left-arm command kept the jaws closed. These results do not establish a unique failure cause or rule out every possible history change.

The onset criterion required both selected back-arm commands to pass native IK, command a jaw width at most 0.02 m, and request Y at most -0.01 m and -0.05 m respectively. It also required a mean shift of at least 0.10 m toward negative Y and either a valid open-jaw left descent or an IK escape. The frozen next step is a controlled training protocol.

## Evidence and reproduction limits

[observations.csv](observations.csv) contains every request, and [run.json](run.json) records the checkpoint, source hashes, budgets, limits and prior failed attempt. [archived-probe.tar.gz](archived-probe.tar.gz) contains the executed scripts, prepared inputs, source observations, frozen criteria, control records and raw responses. Each member has a SHA256 entry in its `MANIFEST.json`; [artifact-integrity.json](artifact-integrity.json) pins the archive itself.

Extract the archive outside the checkout. The recorded command and `work/remote-config.json` describe the original host. Replaying it requires the pinned base model, adapter and native TOWER IK environment, with paths changed to the corresponding local files. The archive does not include model weights. No clean public Halo-image reproduction is claimed, and this is not the final submission evaluation command.

The baseline policy and server are prior participant work. They build on [TOWER](https://github.com/tower-benchmark/TOWER), [TOWER-SimData](https://huggingface.co/datasets/tower-benchmark/TOWER-SimData), and [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it). The earlier physical development rollout remains one grasp, zero placements and task failure. Official eligibility and final submission results remain unset.

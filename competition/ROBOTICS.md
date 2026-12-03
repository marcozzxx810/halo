# Robotics development diagnostics

The [history-contract SFT comparison](robotics/CONTRACT_SFT.md) contains the completed training pair and paired development episodes. Its independent review retained M1 for exploration. The subsequent [self-distillation experiment](robotics/SELF_DISTILL.md) is blocked before training. Official-image reproduction and confirmatory evaluation remain pending.

## Restore an archived model input

The request archive stores image digests instead of image bytes. Restore a request before comparing prompts so its camera bytes, ordering, and recorded robot state can be checked. This command does not call the model or score a rollout:

```bash
python scripts/environments/inference/tower_archive.py \
  --interaction /data/development/interactions/019 \
  --expected-request-sha256 <digest-from-the-frozen-input-manifest> \
  --output /data/probes/restored-019
```

The input directory contains `request.inspect.json`, `input-state-command.json`, `metadata.json`, and four camera PNGs. The tool accepts the single-turn v3 archive format. It checks each image against both stored receipts and requires the request state to match the separately recorded observation. It preserves the system text, sampling settings, and model name.

The output directory must be new and outside the source interaction. `request.json` contains the restored API payload; `receipt.json` records input, output, and restoration-code hashes. Both the original observations and any later prompt modifications remain development data. An offline action-selection score cannot establish a physical grasp or placement.

## Validation

The archive tests cover input preservation, changed image bytes, changed request text, camera relabeling, inconsistent state or model identity, and existing-output protection:

```bash
pytest -m cpu tests/cpu/entrypoints/test_tower_archive.py
```

The seven tests and Ruff checks passed on the development host. Restoration also passed on the saved v3 observation at 30.4 simulated seconds. The full Halo-image conventions suite has not run yet.

## Prior materials

The archives come from the participant's pre-existing [TOWER](https://github.com/tower-benchmark/TOWER) diagnostics and use [TOWER-SimData](https://huggingface.co/datasets/tower-benchmark/TOWER-SimData) demonstrations. The model is [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it). These prior materials and the earlier v3 training run are not new contributions of this submission.

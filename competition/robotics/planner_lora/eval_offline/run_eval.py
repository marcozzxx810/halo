"""Single-command portable 3-seed OFFLINE-8turn-v1.2 evaluator for Halo 1.3.0.

Runs with zero cv2 dependency and no authentication tokens on public Hugging Face
repositories or local directories. Evaluates either a single arm (base or
adapter) or a paired Base vs. Fine-Tuned comparison across 3 fixed seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


DEFAULT_SEEDS = (202612051, 202612052, 202612053)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_local_or_hf(ref: str, repo_type: str = "model") -> Path:
    p = Path(ref)
    if p.exists():
        return p.resolve()
    from huggingface_hub import snapshot_download  # lazy import inside Halo image

    local_dir = snapshot_download(repo_id=ref, repo_type=repo_type)
    return Path(local_dir).resolve()


def find_manifest(eval_root: Path) -> Path:
    for cand in (
        eval_root / "offline_manifest.json",
        eval_root / "reserve" / "offline_manifest.json",
    ):
        if cand.is_file():
            return cand
    matches = sorted(eval_root.rglob("offline_manifest.json"))
    if not matches:
        raise FileNotFoundError(f"Could not find offline_manifest.json under {eval_root}")
    return matches[0]


def run_seed(
    here: Path,
    base_dir: Path,
    base_sha: str,
    manifest: Path,
    seed: int,
    out_dir: Path,
    adapter_dir: Path | None,
) -> None:
    cmd = [
        sys.executable,
        "-B",
        str(here / "rua_offline_eval.py"),
        "--base-model",
        str(base_dir),
        "--base-sha256",
        base_sha,
        "--eval-manifest",
        str(manifest),
        "--seed",
        str(seed),
        "--output",
        str(out_dir),
    ]
    if adapter_dir is None:
        cmd.extend(["--scope", "base"])
    else:
        adapter_wt = adapter_dir / "adapter_model.safetensors"
        adapter_cfg = adapter_dir / "adapter_config.json"
        cmd.extend(
            [
                "--scope",
                "llm_only",
                "--adapter",
                str(adapter_dir),
                "--adapter-sha256",
                sha256_file(adapter_wt),
                "--adapter-config-sha256",
                sha256_file(adapter_cfg),
            ]
        )
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Portable 3-seed RUA v2.1 offline evaluator")
    ap.add_argument("--base-model", default="google/gemma-4-E4B-it")
    ap.add_argument("--adapter", default=None, help="Optional LoRA adapter path or HF repo ID")
    ap.add_argument("--eval-data", required=True, help="Local dir or HF dataset repo with offline_manifest.json")
    ap.add_argument("--output", default="outputs/eval_offline_3seed")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    ap.add_argument("--paired", action="store_true", help="Evaluate both Base and Adapter and write paired comparison")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    base_dir = resolve_local_or_hf(args.base_model, repo_type="model")
    base_sha = sha256_file(base_dir / "model.safetensors")
    eval_dir = resolve_local_or_hf(args.eval_data, repo_type="dataset")
    manifest = find_manifest(eval_dir)
    adapter_dir = resolve_local_or_hf(args.adapter, repo_type="model") if args.adapter else None

    out_root = Path(args.output).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    base_dirs = []
    ft_dirs = []
    if args.paired or adapter_dir is None:
        for seed in args.seeds:
            d = out_root / f"Base_{seed}"
            run_seed(here, base_dir, base_sha, manifest, seed, d, None)
            base_dirs.append(d)
    if adapter_dir is not None:
        for seed in args.seeds:
            d = out_root / f"FT_{seed}"
            run_seed(here, base_dir, base_sha, manifest, seed, d, adapter_dir)
            ft_dirs.append(d)

    if len(base_dirs) == 3 and len(ft_dirs) == 3:
        cmp_out = out_root / "paired_comparison_36ep.json"
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(here / "compare_offline_eval.py"),
                "--base-runs",
                *[str(p) for p in base_dirs],
                "--ft-runs",
                *[str(p) for p in ft_dirs],
                "--eval-manifest",
                str(manifest),
                "--output",
                str(cmp_out),
            ],
            check=True,
        )
        summary = json.loads(cmp_out.read_text())
        print(
            json.dumps(
                {
                    "status": summary.get("offline_status"),
                    "episodes": summary.get("offline_episode_count"),
                    "base_acc_pct": round(100.0 * summary.get("offline_base_8turn_tool_decision_accuracy", 0.0), 2),
                    "ft_acc_pct": round(100.0 * summary.get("offline_ft_8turn_tool_decision_accuracy", 0.0), 2),
                    "delta_pp": summary.get("offline_ft_minus_base_delta_pp"),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()

"""Single-point Modal 2x NVIDIA H200 reproduction launcher for Halo opt-gemma (GPU V6).

License: Apache-2.0 (separable competition harness).

Usage (cold anonymous reproduction of the official submission.yaml run.command):
    modal run competition/opt_gemma_gpu/modal_repro.py --point 1024x6

Usage (warm Volume v2 cache reuse):
    modal run competition/opt_gemma_gpu/modal_repro.py --point 1024x6 --use-volume
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import time

import modal

APP_NAME = "halo-opt-gemma-v6-repro"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
DEFAULT_REPO_URL = "https://github.com/marcozzxx810/halo.git"
DEFAULT_BRANCH = "opt-gemma-gpu"
BASE_COMMIT = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
HEAD_COMMIT = "0d978a265acb3d25ecfdd8de9d5efce1201d5fa7"
ROW_ID = "gemma4-26b-a4b-sft-ep2"

app = modal.App(APP_NAME)
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env({"HALO_IN_CONTAINER": "1"})
)
cache_vol = modal.Volume.from_name(
    "halo-opt-gemma-hf-cache-v2", create_if_missing=True, version=2
)


def _extract_reference_result(output: str) -> dict:
    for line in reversed(output.splitlines()):
        if line.startswith("REFERENCE_RESULT "):
            return json.loads(line[len("REFERENCE_RESULT ") :])
    raise RuntimeError("Missing REFERENCE_RESULT line in compare.py measure output")


def _run_measure(
    repo_dir: pathlib.Path,
    commit: str,
    point: str,
    scratch_root: pathlib.Path,
    env: dict[str, str],
) -> tuple[dict, float]:
    subprocess.run(["git", "checkout", "-f", commit], cwd=repo_dir, check=True)
    cmd = [
        "python",
        "scripts/benchmarks/reference/compare.py",
        "measure",
        ROW_ID,
        "--point",
        point,
        "--root",
        str(scratch_root),
    ]
    t0 = time.time()
    proc = subprocess.run(
        cmd, cwd=repo_dir, env=env, text=True, capture_output=True, check=False
    )
    elapsed = time.time() - t0
    print(f"\n=== {commit[:8]} {point} (rc={proc.returncode}, {elapsed:.1f}s) ===", flush=True)
    if proc.stdout:
        print(proc.stdout[-4000:], flush=True)
    if proc.stderr:
        print(proc.stderr[-2000:], flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"compare.py measure failed for {commit} (rc={proc.returncode})")
    return _extract_reference_result(proc.stdout), elapsed


@app.function(
    image=image,
    gpu="H200:2",
    cpu=16.0,
    memory=131072,
    volumes={"/cache": cache_vol.read_only()},
    timeout=1800,
    retries=0,
)
def run_single_point(
    point: str = "1024x6",
    repo_url: str = DEFAULT_REPO_URL,
    branch: str = DEFAULT_BRANCH,
    use_volume: bool = False,
    warm_second_pass: bool = True,
) -> dict:
    """Run base vs V6 compare.py measure on 2x H200 and verify matching batch_digests_sha256."""
    t_total = time.time()
    subprocess.run(
        ["sysctl", "-w", "net.ipv4.ip_local_port_range=32768 60999"], check=True
    )

    work = pathlib.Path("/tmp/halo-v6-repro")
    repo_dir = work / "repo"
    if repo_dir.exists():
        subprocess.run(["rm", "-rf", str(work)], check=True)
    work.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        ["git", "clone", "--branch", branch, repo_url, str(repo_dir)], check=True
    )
    ref_diff = subprocess.check_output(
        ["git", "diff", BASE_COMMIT, HEAD_COMMIT, "--", "scripts/benchmarks/reference/"],
        cwd=repo_dir,
        text=True,
    )
    assert len(ref_diff) == 0, f"Reference kit modified: {len(ref_diff)} bytes"

    hf_home = "/cache/hf_cache" if use_volume else str(work / "hf_cache_cold")
    env = {
        **os.environ,
        "HF_HOME": hf_home,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    if use_volume:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"

    base_root = work / "scratch_base"
    head_root = work / "scratch_head"
    base_res, base_s = _run_measure(repo_dir, BASE_COMMIT, point, base_root, env)
    head_res, head_s = _run_measure(repo_dir, HEAD_COMMIT, point, head_root, env)

    if warm_second_pass:
        # compare.py measure has no discarded warm-up; second pass reports steady-state rate.
        base_res, base_s2 = _run_measure(repo_dir, BASE_COMMIT, point, base_root, env)
        head_res, head_s2 = _run_measure(repo_dir, HEAD_COMMIT, point, head_root, env)
    else:
        base_s2, head_s2 = 0.0, 0.0

    b_digest = base_res.get("batch_digests_sha256")
    h_digest = head_res.get("batch_digests_sha256")
    assert b_digest and b_digest == h_digest, (
        f"batch_digests_sha256 mismatch: base={b_digest} vs head={h_digest}"
    )

    total_min = (time.time() - t_total) / 60.0
    summary = {
        "row": ROW_ID,
        "point": point,
        "base_commit": BASE_COMMIT,
        "head_commit": HEAD_COMMIT,
        "kit_diff_bytes": 0,
        "use_volume": use_volume,
        "batch_digests_sha256": b_digest,
        "base_result": base_res,
        "head_result": head_res,
        "first_pass_seconds": {"base": round(base_s, 1), "head": round(head_s, 1)},
        "second_pass_seconds": {"base": round(base_s2, 1), "head": round(head_s2, 1)},
        "total_minutes": round(total_min, 2),
    }
    print("\nREPRO_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(
    point: str = "1024x6",
    repo_url: str = DEFAULT_REPO_URL,
    branch: str = DEFAULT_BRANCH,
    use_volume: bool = False,
    warm_second_pass: bool = True,
) -> None:
    run_single_point.remote(
        point=point,
        repo_url=repo_url,
        branch=branch,
        use_volume=use_volume,
        warm_second_pass=warm_second_pass,
    )

"""SM90 bitwise launch/staging parity, including consecutive steps with no host readback."""

from unittest.mock import patch

import torch
from torch import nn

from halo.env import env_pinned
from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16
from tests.common.harness import gpu_test_main, record_check


def _tensor(n, offset, fill):
    storage = torch.empty(n + offset, device="cuda", dtype=torch.bfloat16)
    result = storage[offset:]
    if torch.is_tensor(fill):
        result.copy_(fill)
    else:
        result.fill_(fill)
    return result


def _run(multi, reuse, stream):
    generator = torch.Generator().manual_seed(203)
    # More than a full table, mixed NUMEL divisibility and independent pointer alignment flags.
    sizes = [32] * 320 + [1, 15, 16, 17, 1024, 4099, 65537, 0]
    params = [
        nn.Parameter(_tensor(n, (0 if i < 300 else i % 2), torch.randn(n, generator=generator)))
        for i, n in enumerate(sizes)
    ]
    optimizer = AdamWBF16(
        [
            {"params": params[:320], "param_names": [f"weight.{i}" for i in range(320)]},
            {
                "params": params[320:],
                "param_names": [f"weight.{i}" for i in range(320, len(params))],
                "lr": 0.003,
                "betas": (0.8, 0.95),
                "weight_decay": 0.0,
            },
        ],
        lr=0.01,
    )
    for i, p in enumerate(params):
        optimizer.state[p] = {
            "step": i % 7,
            "exp_avg": _tensor(p.numel(), (0 if i < 300 else (i // 2) % 2), 0.01),
            "exp_avg_sq": _tensor(p.numel(), (0 if i < 300 else (i // 4) % 2), 0.02),
        }
    # Stage inputs before the stress window; pageable CPU->CUDA copies inside it would hide DMA ownership bugs.
    gradients = [[torch.randn(p.numel(), generator=generator).to("cuda") for p in params] for _ in range(8)]
    scale = torch.tensor(0.300001, device="cuda")
    flags = {value: torch.tensor(value, device="cuda") for value in (False, True)}
    snapshots, widths, counts = [], [], []
    real_launch = adamw_bf16._launch_fused

    def launch(*args):
        widths.append(args[-1])
        counts.append(len(args[0]))
        return real_launch(*args)

    with (
        env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", str(int(multi))),
        env_pinned("HALO_ADAMW_BF16_REUSE_STAGING", str(int(reuse))),
        patch.object(adamw_bf16, "_launch_fused", launch),
        torch.cuda.stream(stream),
    ):
        torch.cuda._sleep(2_000_000)
        for step in range(8):
            optimizer.zero_grad(set_to_none=True)
            for i, p in enumerate(params):
                if i >= 300 and i % 19 == step:
                    continue
                grad = gradients[step][i]
                if step == 2:
                    grad.zero_()
                if step == 4:
                    grad.fill_(float("nan"))
                p.grad = _tensor(p.numel(), (0 if i < 300 else (i + step) % 3), grad)
            if step % 2:
                optimizer.defer_grad_scale(scale)
            skipped = step in (1, 4)
            if step != 0:
                optimizer.skip_next_step_if(flags[skipped])
            versions = [p._version for p in params]
            optimizer.step()
            assert [p._version for p in params] == [
                v + int(p.grad is not None) for v, p in zip(versions, params, strict=True)
            ]
            if step != 0:
                optimizer.settle_step(skipped)
            # Clones queue device work; no .item(), torch.equal(), or synchronize until all eight steps finish.
            snapshots.append(
                [
                    (
                        p.detach().clone(),
                        optimizer.state[p]["exp_avg"].clone(),
                        optimizer.state[p]["exp_avg_sq"].clone(),
                        optimizer.state[p]["step"],
                    )
                    for p in params
                ]
            )
    assert set(widths) == ({256} if multi else {1})
    assert max(counts) == (256 if multi else 1)
    if reuse:
        assert all(len(ring) == 2 for ring in optimizer._table_pool._rings.values())
        assert len(optimizer._table_pool._rings) == 1
    return snapshots


def test_sm90_bitwise():
    assert torch.cuda.get_device_capability() == (9, 0), "Run this qualification on SM90"
    stream = torch.cuda.Stream()
    # Use the selected stream for setup too, so every input and state has the same ordering.
    with torch.cuda.stream(stream):
        reference = _run(False, False, stream)
        variants = [_run(True, True, stream), _run(False, True, stream)]
    stream.synchronize()
    for variant in variants:
        for step, (expected, actual) in enumerate(zip(reference, variant, strict=True)):
            for i, (a, b) in enumerate(zip(expected, actual, strict=True)):
                assert a[3] == b[3], (step, i, "step")
                for role, left, right in zip(("weight", "exp_avg", "exp_avg_sq"), a[:3], b[:3], strict=True):
                    assert torch.equal(left, right), (step, i, role)


def test_noncontiguous_is_rejected():
    for multi in ("0", "1"):
        for role in ("parameter", "gradient"):
            with env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", multi):
                data = torch.ones(8, 8, device="cuda", dtype=torch.bfloat16)
                p = nn.Parameter(data.t() if role == "parameter" else data)
                p.grad = torch.ones_like(data).t() if role == "gradient" else torch.ones_like(p)
                optimizer = AdamWBF16([("weight", p)])
                try:
                    optimizer.step()
                except ValueError as exc:
                    assert "contiguous, element-aligned local shards" in str(exc)
                else:
                    raise AssertionError(f"{role} stride silently accepted")


@gpu_test_main(exact_world_size=1, prefix="adamw_bf16_sm90_parity", partial_state=False)
def run(ctx):
    checks = {}
    record_check(checks, "bitwise_multi_and_staging", test_sm90_bitwise)
    record_check(checks, "noncontiguous_rejected", test_noncontiguous_is_rejected)
    return {"checks": checks}


if __name__ == "__main__":
    run()

"""SM90 bitwise parity for register limits, deferred expert scaling and validated table reuse."""

from unittest.mock import patch

import torch

from halo.env import env_pinned
from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16
from tests.common.harness import gpu_test_main, record_check


def _run(*, maxnreg, cache, deferred, clip, skip):
    generator = torch.Generator().manual_seed(5127)
    # Both expert and dense partitions fill a table; include partial tiles and independently changing grad pointers.
    sizes = [32] * 520 + [17, 1024, 4099, 65537]
    params = [torch.nn.Parameter(torch.randn(n, generator=generator).to("cuda", dtype=torch.bfloat16)) for n in sizes]
    optimizer = AdamWBF16([{"params": params, "param_names": [f"weight.{i}" for i in range(len(params))]}], lr=0.003)
    for p in params:
        p.grad = torch.empty_like(p)
    gradients = [
        [torch.randn(p.shape, generator=generator).to("cuda", dtype=p.dtype) for p in params] for _ in range(5)
    ]
    coefficient = torch.tensor(0.300001, device="cuda")
    skip_flags = [torch.tensor(skip and step == 2, device="cuda") for step in range(5)]
    snapshots, table_builds = [], []
    real_tables = adamw_bf16._launch_tables
    builds = 0

    def tables(updates):
        nonlocal builds
        builds += 1
        return real_tables(updates)

    with (
        env_pinned("HALO_ADAMW_BF16_SM90_MAXNREG", str(maxnreg)),
        env_pinned("HALO_ADAMW_BF16_CACHE_TABLES", str(int(cache))),
        patch.object(adamw_bf16, "_launch_tables", tables),
    ):
        for step, grads in enumerate(gradients):
            before_builds = builds
            for i, (p, grad) in enumerate(zip(params, grads, strict=True)):
                if step == 3:
                    p.grad = p.grad.clone()
                p.grad.copy_(grad)
                if i % 2 == 0 and not deferred:
                    p.grad.div_(2)
            if deferred:
                optimizer.defer_expert_grad_scale(frozenset(id(p) for p in params[::2]), 0.5)
            if clip:
                optimizer.defer_grad_scale(coefficient)
            optimizer.skip_next_step_if(skip_flags[step])
            optimizer.step()
            optimizer.settle_step(skip and step == 2)
            snapshots.append(
                [
                    (
                        p.clone(),
                        optimizer.state[p]["exp_avg"].clone(),
                        optimizer.state[p]["exp_avg_sq"].clone(),
                        optimizer.state[p]["step"],
                    )
                    for p in params
                ]
            )
            table_builds.append(builds - before_builds)
    if cache:
        assert table_builds[0] > 0 and table_builds[3] > 0, table_builds
        assert table_builds[1] == table_builds[2] == table_builds[4] == 0, table_builds
    else:
        assert all(count > 0 for count in table_builds), table_builds
    assert optimizer._grad_scale is None and optimizer._deferred_expert_scale is None
    return snapshots


def _assert_equal(expected, actual):
    for step, (left, right) in enumerate(zip(expected, actual, strict=True)):
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            assert a[3] == b[3], (step, i, "step")
            for role, x, y in zip(("parameter", "exp_avg", "exp_avg_sq"), a[:3], b[:3], strict=True):
                assert torch.equal(x, y), (step, i, role)


def test_sm90_v5_exact_parity():
    assert torch.cuda.get_device_capability() == (9, 0), "Run V5 qualification on SM90"
    for clip in (False, True):
        for skip in (False, True):
            reference = _run(maxnreg=32, cache=False, deferred=False, clip=clip, skip=skip)
            for maxnreg, cache, deferred in ((0, False, False), (32, False, True), (32, True, False), (0, True, True)):
                _assert_equal(reference, _run(maxnreg=maxnreg, cache=cache, deferred=deferred, clip=clip, skip=skip))
            if skip:
                for a, b in zip(reference[1], reference[2], strict=True):
                    assert a[3] == b[3]
                    assert all(torch.equal(x, y) for x, y in zip(a[:3], b[:3], strict=True))


@gpu_test_main(exact_world_size=1, prefix="adamw_bf16_v5_parity", partial_state=False)
def run(ctx):
    checks = {}
    record_check(checks, "sm90_v5_bitwise", test_sm90_v5_exact_parity)
    return {"checks": checks}


if __name__ == "__main__":
    run()

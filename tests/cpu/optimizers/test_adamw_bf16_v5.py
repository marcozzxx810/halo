"""V5 expert scaling, optimizer cleanup and pointer-validated launch metadata on real CPU tensors."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tests.common.adamw_bf16_cpu import load_optimizer


@pytest.fixture
def scope():
    return load_optimizer()


def _optimizer(scope, dtype=torch.bfloat16, fused=False):
    params = [torch.nn.Parameter(torch.linspace(-1, 1, 257).to(dtype)) for _ in range(3)]
    optimizer = scope["AdamWBF16"](
        [{"params": params, "param_names": ["expert.a", "dense", "expert.b"]}], use_triton=fused
    )
    return optimizer, params


@pytest.mark.parametrize("divisor", [2, 4])
@pytest.mark.parametrize("clip", [None, 0.300001, 1.0])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("skip", [False, True])
def test_deferred_eager_matches_in_place_divide(scope, divisor, clip, dtype, skip):
    reference, expected = _optimizer(scope, dtype)
    deferred, actual = _optimizer(scope, dtype)
    for step in range(3):
        for i, (a, b) in enumerate(zip(expected, actual, strict=True)):
            grad = torch.linspace(-0.9 + step * 0.1, 0.8, a.numel()).to(dtype)
            a.grad, b.grad = grad.clone(), grad.clone()
            if i != 1:
                a.grad.div_(divisor)
        deferred.defer_expert_grad_scale(frozenset(id(p) for p in actual[::2]), 1 / divisor)
        if clip is not None:
            for optimizer in (reference, deferred):
                optimizer.defer_grad_scale(torch.tensor(clip))
        for optimizer in (reference, deferred):
            optimizer.skip_next_step_if(torch.tensor(skip and step == 1))
            optimizer.step()
            optimizer.settle_step(skip and step == 1)
        for a, b in zip(expected, actual, strict=True):
            assert torch.equal(a, b)
            for key in ("exp_avg", "exp_avg_sq"):
                assert torch.equal(reference.state[a][key], deferred.state[b][key])
        assert deferred._grad_scale is None and deferred._deferred_expert_scale is None


@pytest.mark.parametrize("where", ["closure", "update"])
def test_exception_clears_both_scales(scope, where):
    optimizer, params = _optimizer(scope)
    params[0].grad = torch.ones_like(params[0])
    optimizer.defer_grad_scale(torch.tensor(0.3))
    optimizer.defer_expert_grad_scale(frozenset({id(params[0])}), 0.5)

    def fail(*args):
        raise RuntimeError("intentional step failure")

    if where == "update":
        scope["_eager_adam_bf16_step"] = fail
    with pytest.raises(RuntimeError, match="intentional step failure"):
        optimizer.step(fail if where == "closure" else None)
    assert optimizer._grad_scale is None and optimizer._deferred_expert_scale is None
    assert optimizer._table_pool._active is None


def test_zero_grad_discards_scale_and_invalid_scales_raise(scope):
    optimizer, params = _optimizer(scope)
    optimizer.defer_expert_grad_scale(frozenset({id(params[0])}), 0.25)
    optimizer.zero_grad()
    assert optimizer._deferred_expert_scale is None
    for scale in (0.3, 0, -0.5, float("nan"), float("inf"), 2):
        with pytest.raises(ValueError, match="reciprocal power of two"):
            optimizer.defer_expert_grad_scale(frozenset({id(params[0])}), scale)


@pytest.mark.parametrize(
    "capability,override,expected",
    [((9, 0), 0, None), ((9, 0), 32, 32), ((9, 0), 64, 64), ((10, 0), 0, 32), ((10, 3), 64, 32), ((8, 0), 0, 32)],
)
def test_register_limit(scope, capability, override, expected):
    scope["_device_capability"] = lambda device: capability
    scope["flags"] = {"HALO_ADAMW_BF16_SM90_MAXNREG": override}
    assert scope["_max_registers"](torch.device("cuda")) == expected


def _updates(scope, params, step=1):
    return [
        scope["_fused_update"](p, f"p.{i}", {"step": step, "exp_avg": ea, "exp_avg_sq": easq}, group)
        for i, (p, ea, easq, group) in enumerate(params)
    ]


def test_table_cache_reuses_layout_but_refreshes_seed_and_hparams(scope):
    optimizer, params = _optimizer(scope)
    for p in params:
        p.grad = torch.ones_like(p)
    state = [(p, torch.zeros_like(p), torch.zeros_like(p), optimizer.param_groups[0]) for p in params]
    cache = scope["_TableLayoutCache"]()
    updates = _updates(scope, state)
    with cache.step():
        index, _, programs = cache.tables(updates)
    original = index.clone()
    state[0][3]["lr"] *= 2
    updates = _updates(scope, state, step=2)
    with cache.step():
        next_index, hparams, next_programs = cache.tables(updates)
    reference, reference_hparams, reference_programs = scope["_launch_tables"](updates)
    assert next_index is index and programs == next_programs == reference_programs
    assert torch.equal(next_index, reference) and torch.equal(hparams, reference_hparams)
    assert not torch.equal(original[scope["_ROW_SEED"]], next_index[scope["_ROW_SEED"]])
    for row in (0, 1, 3, 4, 5, 6):
        assert torch.equal(original[row], next_index[row])


@pytest.mark.parametrize("role", ["param", "grad", "exp_avg", "exp_avg_sq", "numel", "stride"])
def test_table_cache_invalidates_every_live_pointer_and_shape(scope, role):
    optimizer, params = _optimizer(scope)
    p = params[0]
    p.grad = torch.ones_like(p)
    state = [(p, torch.zeros_like(p), torch.zeros_like(p), optimizer.param_groups[0])]
    cache = scope["_TableLayoutCache"]()
    with cache.step():
        first, _, _ = cache.tables(_updates(scope, state))
    if role == "param":
        p.data = p.data.clone()
    elif role == "grad":
        p.grad = p.grad.clone()
    elif role in ("exp_avg", "exp_avg_sq"):
        row = list(state[0])
        i = 1 if role == "exp_avg" else 2
        row[i] = row[i].clone()
        state[0] = tuple(row)
    elif role == "numel":
        p.grad = None
        p.data = torch.ones(513, dtype=p.dtype)
        p.grad = torch.ones_like(p)
        state[0] = (p, torch.zeros_like(p), torch.zeros_like(p), state[0][-1])
    else:
        # Same pointer/numel; a changed stride must still be rejected on a would-be hit.
        p.data = torch.ones(16, 16, dtype=p.dtype)
        p.grad = torch.ones_like(p)
        state[0] = (p, torch.zeros_like(p), torch.zeros_like(p), state[0][-1])
        with cache.step():
            cache.tables(_updates(scope, state))
        p.grad = p.grad.t()
        with pytest.raises(ValueError, match="contiguous, element-aligned"):
            cache.tables(_updates(scope, state))
        return
    with cache.step():
        new, _, _ = cache.tables(_updates(scope, state))
    assert new is not first
    expected, _, _ = scope["_launch_tables"](_updates(scope, state))
    assert torch.equal(new, expected)
    assert len(cache._entries) == 1
    with cache.step():
        pass
    assert not cache._entries


class _CudaParameter(torch.nn.Parameter):
    @property
    def is_cuda(self):
        return True


@pytest.mark.parametrize("clip", [None, 0.300001])
@pytest.mark.parametrize("skip", [False, True])
def test_fused_partition_scales_and_skip(scope, clip, skip):
    params = [_CudaParameter(torch.ones(17, dtype=torch.bfloat16)) for _ in range(4)]
    for p in params:
        p.grad = torch.linspace(-0.5, 0.5, 17).bfloat16()
    optimizer = scope["AdamWBF16"]([{"params": params, "param_names": [f"p.{i}" for i in range(4)]}])
    scope["_tensors_per_launch"] = lambda device: 1 if clip is None else 256
    launches = []

    def launch(updates, scale, flag, staging, table_cache):
        launches.append((list(updates), scale, flag))
        for update in updates:
            p, grad, _, _ = update.tensors
            effective = grad if scale is None else (grad.float() * scale.bfloat16().float()).bfloat16()
            expected = grad.clone()
            if id(p) in expert_ids:
                expected.div_(2)
            if clip is not None:
                expected.mul_(torch.tensor(clip).bfloat16())
            assert torch.equal(effective, expected)

    scope["_fused_adam_bf16_step"] = launch
    optimizer._table_pool.step = lambda capacity: nullcontext(None)
    expert_ids = frozenset(id(p) for p in params[::2])
    optimizer.defer_expert_grad_scale(expert_ids, 0.5)
    if clip is not None:
        optimizer.defer_grad_scale(torch.tensor(clip))
    optimizer.skip_next_step_if(torch.tensor(skip))
    optimizer.step()
    assert len(launches) == (4 if clip is None else 2)
    assert {id(u.param) for updates, _, _ in launches for u in updates} == {id(p) for p in params}
    assert all(bool(flag) == skip for _, _, flag in launches)
    assert optimizer._deferred_expert_scale is None
    if clip is None:
        cached = next(iter(optimizer._expert_scale_tensors.values()))
        optimizer.defer_expert_grad_scale(expert_ids, 0.5)
        optimizer.step()
        assert next(iter(optimizer._expert_scale_tensors.values())) is cached


def test_fused_eligibility_rejects_every_nonfused_expert(scope):
    bf16 = _CudaParameter(torch.ones(4, dtype=torch.bfloat16))
    fp32 = _CudaParameter(torch.ones(4, dtype=torch.float32))
    for p in (bf16, fp32):
        p.grad = torch.ones_like(p)
    optimizer = scope["AdamWBF16"]([{"params": [bf16, fp32], "param_names": ["bf16", "fp32"]}])
    scope["to_local"] = lambda t: SimpleNamespace(dtype=t.dtype, is_cuda=True, is_contiguous=lambda: t.is_contiguous())
    assert optimizer.supports_deferred_expert_grad_div([bf16])
    assert not optimizer.supports_deferred_expert_grad_div([bf16, fp32])
    optimizer._use_triton = False
    assert not optimizer.supports_deferred_expert_grad_div([bf16])
    optimizer._use_triton = True
    scope["to_local"] = lambda t: t
    assert not optimizer.supports_deferred_expert_grad_div([bf16]), "CPU local storage must never qualify"


@pytest.mark.parametrize("enabled", [False, True])
def test_table_cache_ablation_reaches_launch(scope, monkeypatch, enabled):
    optimizer, params = _optimizer(scope)
    p = params[0]
    p.grad = torch.ones_like(p)
    updates = _updates(scope, [(p, torch.zeros_like(p), torch.zeros_like(p), optimizer.param_groups[0])])
    cache = scope["_TableLayoutCache"]()
    scope["flags"] = {"HALO_ADAMW_BF16_CACHE_TABLES": enabled}
    builds, launches = [], []
    real_tables = scope["_launch_tables"]

    def tables(updates):
        builds.append(True)
        return real_tables(updates)

    scope["_launch_tables"] = tables
    scope["_launch_fused"] = lambda *args: launches.append(args)
    scope["_tensors_per_launch"] = lambda device: 256
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda tensor: tensor)
    for _ in range(3):
        with cache.step():
            scope["_fused_adam_bf16_step"](updates, None, None, table_cache=cache)
    assert len(builds) == (1 if enabled else 3)
    assert len(launches) == 3
    assert all(torch.equal(launches[0][1], launch[1]) for launch in launches)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

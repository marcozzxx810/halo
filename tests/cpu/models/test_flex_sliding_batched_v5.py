"""Shared interval masks, single batched Flex calls and both warm-up graph families on CPU."""

import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention

from tests.common.adamw_bf16_cpu import load_definitions


@pytest.fixture
def scope():
    namespace = {
        "torch": torch,
        "BlockMask": BlockMask,
        "_TILE": 128,
        "_INTERVAL_ROWS": 256,
        "_BLOCK_MASKS_ATTR": "_test_block_masks",
        "_TUNED_HEAD_DIM": 256,
        "is_blackwell_gpu": lambda: False,
        "to_autocast_dtype": lambda *args: args,
        "env_flag": lambda name, default: namespace.get("flags", {}).get(name, default),
        "logger": logging.getLogger(__name__),
        "SDPA_FLEX_SLIDING": "sdpa_flex_sliding",
        "effective_attn_implementation": lambda config: "sdpa_flex_sliding",
    }
    return load_definitions(
        "halo/models/attention/sdpa_flex_sliding.py",
        namespace,
        {
            "_pad_to_tile",
            "_key_interval_metadata",
            "key_intervals",
            "interval_block_mask",
            "row_block_masks",
            "_padded_rows",
            "_block_sparse_attention",
            "warm_flex_sliding_kernels",
        },
    )


def _mask(batch=3, seq=259, distinct=False):
    positions = torch.arange(seq)
    mask = (positions[:, None] >= positions[None]) & (positions[:, None] - positions[None] < 127)
    mask = mask.expand(batch, 1, seq, seq).clone()
    if distinct:
        for i in range(batch):
            docs = positions // (67 + i * 11)
            mask[i, 0] &= docs[:, None] == docs[None]
    return mask


@pytest.mark.parametrize("distinct", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_mask_identity_and_single_host_read(scope, distinct, enabled):
    scope["flags"] = {"HALO_BATCHED_FLEX_SLIDING": enabled}
    mask = _mask(distinct=distinct)
    original_tolist = torch.Tensor.tolist
    reads = []

    def tolist(t):
        reads.append(t.shape)
        return original_tolist(t)

    with (
        patch.object(torch.Tensor, "item", side_effect=AssertionError("extra host sync")),
        patch.object(torch.Tensor, "tolist", tolist),
    ):
        masks = scope["row_block_masks"](mask)
        assert scope["row_block_masks"](mask) is masks
    assert reads == [torch.Size([2])]
    assert len(masks) == 3
    assert all(m is masks[0] for m in masks[1:]) == (enabled and not distinct)
    q = torch.arange(259)
    for i, bm in enumerate(masks):
        assert torch.equal(bm.mask_mod(0, 0, q[:, None], q[None]), mask[i, 0])


def test_gapped_mask_declines_and_slow_flag_keeps_distinct_objects(scope):
    mask = _mask()
    mask[0, 0, 6, 2] = False
    assert scope["row_block_masks"](mask) is None
    scope["flags"] = {"HALO_FAST_SLIDING_MASK": False}
    masks = scope["row_block_masks"](_mask())
    assert len(masks) == 3 and all(m is not masks[0] for m in masks[1:])


@pytest.mark.parametrize("seq", [128, 259])
@pytest.mark.parametrize("enabled,shared", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("grad", [False, True])
def test_batched_call_and_per_row_fallback(scope, seq, enabled, shared, grad):
    scope["flags"] = {"HALO_BATCHED_FLEX_SLIDING": enabled}
    q = torch.randn(3, 4, 8, seq).transpose(-1, -2).requires_grad_(grad)
    k = torch.randn(3, 2, seq, 8)
    v = torch.randn_like(k)
    masks = [object()] * 3 if shared else [object() for _ in range(3)]
    calls = []

    def flex(q, k, v, **kwargs):
        calls.append((q.shape, kwargs))
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        assert q.requires_grad == k.requires_grad == v.requires_grad == grad
        return q * 2

    scope["_compiled_flex"] = flex
    if enabled and shared:
        scope["_padded_rows"] = lambda t: pytest.fail("batched path split the input")
    result = scope["_block_sparse_attention"](q, k, v, masks, 0.125)
    assert torch.equal(result, (q * 2).transpose(1, 2).contiguous())
    assert len(calls) == (1 if enabled and shared else 3)
    assert calls[0][0][0] == (3 if enabled and shared else 1)
    assert all(call[1]["enable_gqa"] and call[1]["scale"] == 0.125 for call in calls)
    if grad:
        result.sum().backward()
        assert torch.equal(q.grad, torch.full_like(q, 2))


@pytest.mark.parametrize("enabled", [False, True])
def test_warmup_covers_batch_one_and_dynamic_batch_graphs(scope, enabled):
    scope["flags"] = {"HALO_BATCHED_FLEX_SLIDING": enabled}
    scope["flex_attention_calls"] = lambda model: [
        SimpleNamespace(window=64, heads=4, kv_heads=2, head_dim=8, v_head_dim=8, scaling=0.125)
    ]
    calls = []

    def attention(q, k, v, masks, scale):
        calls.append((q.shape[0], q.requires_grad))
        assert len(masks) == q.shape[0]
        assert all(m is masks[0] for m in masks)
        return q + k.repeat_interleave(2, dim=1) + v.repeat_interleave(2, dim=1)

    scope["_block_sparse_attention"] = attention
    scope["warm_flex_sliding_kernels"](SimpleNamespace(config=None), dtype=torch.bfloat16, device=torch.device("cpu"))
    assert calls == ([(1, True), (1, False), (2, True), (2, False)] if enabled else [(1, True), (1, False)])


def test_forward_dynamic_batch_graph_reused_after_size_two(scope):
    # Eager backend runs Dynamo guards on CPU; real Flex backward requires CUDA and lives in the GPU suite.
    torch._dynamo.reset()
    scope["_compiled_flex"] = torch.compile(flex_attention, backend="eager", dynamic=True)

    def run(batch):
        q = torch.randn(batch, 4, 259, 8)
        k = torch.randn(batch, 2, 259, 8)
        v = torch.randn_like(k)
        out = scope["_block_sparse_attention"](q, k, v, scope["row_block_masks"](_mask(batch)), 0.125)
        assert out.shape == (batch, 259, 4, 8)

    try:
        run(1)
        run(2)
        with torch._dynamo.config.patch(error_on_recompile=True):
            run(3)
            run(6)
    finally:
        torch._dynamo.reset()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

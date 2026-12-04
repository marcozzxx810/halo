"""Wide-head dispatch rejects unsupported inputs before probing a CUDA device."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from halo.kernels import wide_head_attention


@pytest.fixture
def eligible_inputs(monkeypatch):
    # Shape metadata exercises CUDA eligibility without allocating GPU tensors.
    monkeypatch.setenv("HALO_WIDE_HEAD_TRITON", "1")
    monkeypatch.setattr(wide_head_attention, "triton", object())
    capability = Mock(return_value=(9, 0))
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    tensors = [
        SimpleNamespace(shape=(1, heads, 4096, 512), dtype=torch.bfloat16, is_cuda=True, device="cuda:0")
        for heads in (16, 2, 2)
    ]
    return tensors, capability


def test_supported_metadata_reaches_capability_check(eligible_inputs):
    tensors, capability = eligible_inputs
    assert wide_head_attention.supports_wide_head_triton(*tensors)
    capability.assert_called_once_with("cuda:0")


def test_kill_switch(monkeypatch, eligible_inputs):
    tensors, capability = eligible_inputs
    monkeypatch.setenv("HALO_WIDE_HEAD_TRITON", "0")
    assert not wide_head_attention.supports_wide_head_triton(*tensors)
    capability.assert_not_called()


def test_missing_triton(monkeypatch, eligible_inputs):
    tensors, capability = eligible_inputs
    monkeypatch.setattr(wide_head_attention, "triton", None)
    assert not wide_head_attention.supports_wide_head_triton(*tensors)
    capability.assert_not_called()


def test_cpu_tensors(eligible_inputs):
    _, capability = eligible_inputs
    q = torch.empty(1, 16, 8, 512, dtype=torch.bfloat16)
    k = torch.empty(1, 2, 8, 512, dtype=torch.bfloat16)
    assert not wide_head_attention.supports_wide_head_triton(q, k, k)
    capability.assert_not_called()


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_wrong_dtype(eligible_inputs, index, dtype):
    tensors, capability = eligible_inputs
    tensors[index].dtype = dtype
    assert not wide_head_attention.supports_wide_head_triton(*tensors)
    capability.assert_not_called()


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("axis,size", [(-1, 256), (-2, 2048)])
def test_wrong_head_dimension_or_sequence_length(eligible_inputs, index, axis, size):
    tensors, capability = eligible_inputs
    shape = list(tensors[index].shape)
    shape[axis] = size
    tensors[index].shape = tuple(shape)
    assert not wide_head_attention.supports_wide_head_triton(*tensors)
    capability.assert_not_called()


@pytest.mark.parametrize("heads", [(15, 2, 2), (16, 2, 4)])
def test_incompatible_gqa_heads(eligible_inputs, heads):
    tensors, capability = eligible_inputs
    for tensor, count in zip(tensors, heads, strict=True):
        tensor.shape = (1, count, 4096, 512)
    assert not wide_head_attention.supports_wide_head_triton(*tensors)
    capability.assert_not_called()


def test_pre_hopper_device(eligible_inputs):
    tensors, capability = eligible_inputs
    capability.return_value = (8, 0)
    assert not wide_head_attention.supports_wide_head_triton(*tensors)
    capability.assert_called_once_with("cuda:0")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

"""Coalesced mask checks preserve every interval, block index and packed-document boundary."""

from unittest.mock import patch

import pytest
import torch

from halo.env import env_pinned
from halo.models.attention import sdpa_flex_sliding as sliding


def _mask(kind, seq=259, batch=3):
    q = torch.arange(seq)
    mask = (q[None] <= q[:, None]).expand(batch, 1, seq, seq).clone()
    if kind == "window":
        mask &= q[:, None] - q[None] < 127
    elif kind == "packed":
        docs = q // 71
        mask &= docs[:, None] == docs[None]
    elif kind == "padding":
        mask[0, :, :, -11:] = False
        mask[1, :, :, :7] = False
        mask[2, :, -13:] = False
    elif kind == "gapped":
        mask[1, :, 7:, 3] = False
    elif kind == "empty":
        mask.zero_()
    return mask


@pytest.mark.parametrize("kind", ["causal", "window", "packed", "padding", "gapped", "empty"])
def test_block_masks_are_bit_identical(kind):
    mask = _mask(kind)
    outputs = []
    for enabled in ("0", "1"):
        with env_pinned("HALO_FAST_SLIDING_MASK", enabled):
            outputs.append(sliding.row_block_masks(mask.clone()))
    slow, fast = outputs
    if slow is None:
        assert fast is None
        return
    for left, right in zip(slow, fast, strict=True):
        for field in (
            "kv_num_blocks",
            "kv_indices",
            "full_kv_num_blocks",
            "full_kv_indices",
            "q_num_blocks",
            "q_indices",
            "full_q_num_blocks",
            "full_q_indices",
        ):
            assert torch.equal(getattr(left, field), getattr(right, field)), (kind, field)
        positions = torch.arange(384)
        assert torch.equal(
            left.mask_mod(0, 0, positions[:, None], positions[None]),
            right.mask_mod(0, 0, positions[:, None], positions[None]),
        )


@pytest.mark.parametrize("kind", ["causal", "window", "packed", "padding", "gapped", "empty"])
def test_document_metadata_and_causal_checks_match(kind):
    mask = _mask(kind)
    results = []
    for enabled in ("0", "1"):
        with env_pinned("HALO_FAST_SLIDING_MASK", enabled):
            results.append(
                (
                    sliding.causal_documents(mask.clone()),
                    sliding._is_dense_sliding_causal_mask(mask.clone(), 259, 259, 127),
                )
            )
    (left, causal_left), (right, causal_right) = results
    assert causal_left == causal_right
    if left is None:
        assert right is None
    else:
        assert torch.equal(left[0], right[0]) and left[1] == right[1]


def test_single_coalesced_check_for_standard_sft_batches():
    original_item, original_tolist = torch.Tensor.item, torch.Tensor.tolist
    checks = []

    def item(tensor, *args):
        checks.append("item")
        return original_item(tensor, *args)

    def tolist(tensor, *args):
        checks.append("tolist")
        return original_tolist(tensor, *args)

    with (
        env_pinned("HALO_FAST_SLIDING_MASK", "1"),
        patch.object(torch.Tensor, "item", item),
        patch.object(torch.Tensor, "tolist", tolist),
    ):
        mask = _mask("window")
        first = sliding.row_block_masks(mask)
        assert checks == ["tolist"]
        assert sliding.row_block_masks(mask) is first
        assert checks == ["tolist"]
        checks.clear()
        assert sliding.causal_documents(_mask("causal")) is not None
        assert checks == ["tolist"]
        checks.clear()
        assert sliding._is_dense_sliding_causal_mask(_mask("window"), 259, 259, 127)
        assert checks == ["item"]


def test_none_mask_requires_no_validation():
    with patch.object(torch.Tensor, "item", side_effect=AssertionError("unexpected host read")):
        assert sliding._is_dense_sliding_causal_mask(None, 259, 259, 127)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

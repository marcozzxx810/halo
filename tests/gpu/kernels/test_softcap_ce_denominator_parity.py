"""Exact loss/dx/dw parity for early versus late softcap normalization on CUDA."""

import torch

from halo.kernels.fused_softcap_ce import fused_softcap_causal_lm_loss, resolve_softcap_denominator
from tests.common.harness import gpu_test_main, record_check


def test_denominator_parity():
    torch.manual_seed(71)
    for shifted in (False, True):
        for empty in (False, True):
            for denominator in (None, 0, -1, 3, 7, 16777217, 3.25):
                labels = torch.randint(0, 257, (2, 13), device="cuda")
                labels[:, 3] = -100
                if empty:
                    labels.fill_(-100)
                shift_labels = labels if shifted else None
                count = None if denominator is None else torch.tensor(denominator, device="cuda")
                x = torch.randn(2, 13, 32, device="cuda", dtype=torch.bfloat16)
                w = torch.randn(257, 32, device="cuda", dtype=torch.bfloat16)
                outputs = []
                for early in (False, True):
                    normalized = resolve_softcap_denominator(labels, shift_labels, count) if early else count
                    hidden, weight = x.clone().requires_grad_(), w.clone().requires_grad_()
                    loss, accuracy = fused_softcap_causal_lm_loss(
                        hidden,
                        weight,
                        labels,
                        softcap=30,
                        shift_labels=shift_labels,
                        num_items_in_batch=normalized,
                        chunk_size=5,
                    )
                    loss.backward()
                    outputs.append((loss.detach(), accuracy, hidden.grad, weight.grad))
                for role, left, right in zip(("loss", "accuracy", "dx", "dw"), *outputs, strict=True):
                    assert (left is None and right is None) or (
                        left is not None and right is not None and torch.equal(left, right)
                    ), (role, shifted, empty, denominator)


@gpu_test_main(exact_world_size=1, prefix="softcap_ce_denominator_parity", partial_state=False)
def run(ctx):
    checks = {}
    record_check(checks, "early_late_exact", test_denominator_parity)
    return {"checks": checks}


if __name__ == "__main__":
    run()

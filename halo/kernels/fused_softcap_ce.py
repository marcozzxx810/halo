"""Single-kernel in-place Triton softcap linear cross-entropy for large-vocab models (e.g., Gemma 4 262k vocab).

Avoids materializing full [B*S, V] fp32 logits by processing hidden rows in chunks:
1. cuBLAS bf16 matmul: raw = F.linear(x_chunk, weight)
2. Single Triton kernel computes softcap(z) = s * tanh(x / s), online log-softmax, per-token NLL,
   per-token correctness (for token_accuracy), and overwrites raw in-place with
   d_raw = (softmax(z) - 1_{j==y}) * (1 - tanh(x/s)^2) * grad_scale.
3. cuBLAS bf16 matmuls accumulate dx and (if weight.requires_grad) dw in-place via addmm_
   (zero fp32 [V, H] buffer, zero per-chunk [V, H] temporary).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from halo.env import env_flag

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


def fused_softcap_ce_enabled() -> bool:
    return env_flag("HALO_FUSED_SOFTCAP_CE", True)


def resolve_softcap_denominator(
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    num_items_in_batch: int | float | torch.Tensor | None,
    ignore_index: int = -100,
) -> float:
    """Resolve the original Python-float denominator; call before the backbone to avoid draining its work."""
    if num_items_in_batch is not None:
        return float(num_items_in_batch.item() if isinstance(num_items_in_batch, torch.Tensor) else num_items_in_batch)
    targets = shift_labels if shift_labels is not None else labels[..., 1:]
    return float((targets != ignore_index).sum().clamp(min=1).item())


def resolve_softcap_device_inv_denom(
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    num_items_in_batch: int | float | torch.Tensor | None,
    ignore_index: int = -100,
) -> torch.Tensor | None:
    """Compute ``1 / denom`` on-device in float64 (matching Python's double-precision reciprocal) cast to float32,
    or ``0.0`` for non-positive denominators, avoiding any host ``.item()`` sync. Returns ``None`` for CPU/scalar
    denominators where the host path incurs no GPU sync."""
    if not env_flag("HALO_SOFTCAP_DEVICE_DENOM", True):
        return None
    if num_items_in_batch is not None:
        if not (isinstance(num_items_in_batch, torch.Tensor) and num_items_in_batch.is_cuda):
            return None
        d = num_items_in_batch.detach().to(dtype=torch.float64).reshape(())
        safe_d = torch.where(d > 0.0, d, 1.0)
        return torch.where(d > 0.0, 1.0 / safe_d, 0.0).to(dtype=torch.float32).reshape(1)
    targets = shift_labels if shift_labels is not None else labels[..., 1:]
    if not targets.is_cuda:
        return None
    d = (targets != ignore_index).sum().clamp(min=1).to(dtype=torch.float64)
    return (1.0 / d).to(dtype=torch.float32).reshape(1)


if triton is not None:

    @triton.jit
    def _inplace_softcap_ce_kernel(
        LOGITS_PTR,
        TARGETS_PTR,
        LOSS_PTR,
        CORRECT_PTR,
        stride_row,
        V: tl.constexpr,
        SOFTCAP: tl.constexpr,
        INV_SOFTCAP: tl.constexpr,
        IGNORE_INDEX: tl.constexpr,
        INV_N_PTR,
        COMPUTE_GRAD: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        y = tl.load(TARGETS_PTR + row)
        row_ptr = LOGITS_PTR + row * stride_row

        inv_n = tl.load(INV_N_PTR).to(tl.float32)
        if y == IGNORE_INDEX or inv_n == 0.0:
            tl.store(LOSS_PTR + row, 0.0)
            tl.store(CORRECT_PTR + row, 0.0)
            if COMPUTE_GRAD:
                zeros = tl.zeros([BLOCK_V], dtype=tl.bfloat16)
                for off in range(0, V, BLOCK_V):
                    cols = off + tl.arange(0, BLOCK_V)
                    tl.store(row_ptr + cols, zeros, mask=cols < V)
            return

        # Pass 1: online max, sum_exp, and argmax (for token_accuracy)
        m = float("-inf")
        d = 0.0
        best_idx = tl.full((), 0, dtype=tl.int32)
        for off in range(0, V, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < V
            x = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            t = tl.extra.cuda.libdevice.tanh(x * INV_SOFTCAP)
            z = tl.where(mask, t * SOFTCAP, float("-inf"))
            blk_max = tl.max(z, axis=0)
            blk_arg = tl.argmax(z, axis=0).to(tl.int32)
            best_idx = tl.where(blk_max > m, off + blk_arg, best_idx)
            m_new = tl.maximum(m, blk_max)
            d = d * tl.exp(m - m_new) + tl.sum(tl.exp(z - m_new), axis=0)
            m = m_new

        lse = m + tl.log(d)
        y_val = tl.load(row_ptr + y).to(tl.float32)
        y_z = tl.extra.cuda.libdevice.tanh(y_val * INV_SOFTCAP) * SOFTCAP
        tl.store(LOSS_PTR + row, lse - y_z)
        tl.store(CORRECT_PTR + row, tl.where(best_idx == y, 1.0, 0.0))

        if COMPUTE_GRAD:
            for off in range(0, V, BLOCK_V):
                cols = off + tl.arange(0, BLOCK_V)
                mask = cols < V
                x = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                t = tl.extra.cuda.libdevice.tanh(x * INV_SOFTCAP)
                z = t * SOFTCAP
                prob = tl.exp(z - lse)
                grad_z = prob - tl.where(cols == y, 1.0, 0.0)
                grad_x = grad_z * (1.0 - t * t) * inv_n
                tl.store(row_ptr + cols, grad_x.to(tl.bfloat16), mask=mask)


class _FusedSoftcapCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w: torch.Tensor,
        y: torch.Tensor,
        softcap: float,
        ignore_index: int,
        inv_n: torch.Tensor,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if triton is None:
            raise RuntimeError("Triton is required for fused softcap cross-entropy.")
        N, _ = x.shape
        V = w.shape[0]
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        compute_grad = need_dx or need_dw

        dx = torch.empty_like(x) if need_dx else None
        dw: torch.Tensor | None = None
        losses = torch.empty((N,), device=x.device, dtype=torch.float32)
        correct = torch.empty((N,), device=x.device, dtype=torch.float32)

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            C = end - start
            xc = x[start:end].contiguous()
            yc = y[start:end].contiguous()
            raw = F.linear(xc, w)
            _inplace_softcap_ce_kernel[(C,)](
                raw,
                yc,
                losses[start:end],
                correct[start:end],
                raw.stride(0),
                V=V,
                SOFTCAP=softcap,
                INV_SOFTCAP=1.0 / softcap,
                IGNORE_INDEX=ignore_index,
                INV_N_PTR=inv_n,
                COMPUTE_GRAD=compute_grad,
                BLOCK_V=8192,
                num_warps=8,
            )
            if need_dx:
                torch.mm(raw, w, out=dx[start:end])
            if need_dw:
                if dw is None:
                    dw = torch.mm(raw.t(), xc)
                else:
                    dw.addmm_(raw.t(), xc)
            del raw

        ctx.save_for_backward(dx, dw)
        return losses.sum() * inv_n.squeeze(0), correct.sum()

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, grad_correct: torch.Tensor):
        dx, dw = ctx.saved_tensors
        return (
            dx * grad_loss if dx is not None else None,
            dw * grad_loss if dw is not None else None,
            None,
            None,
            None,
            None,
            None,
        )


def fused_softcap_causal_lm_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None,
    *,
    softcap: float,
    shift_labels: torch.Tensor | None = None,
    ignore_index: int = -100,
    num_items_in_batch: int | float | torch.Tensor | None = None,
    chunk_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact drop-in causal LM loss + token accuracy for softcapped large-vocab heads."""
    if shift_labels is not None:
        flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        flat_labels = shift_labels.reshape(-1)
    else:
        assert labels is not None
        flat_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.shape[-1])
        flat_labels = labels[..., 1:].reshape(-1)

    valid_count = (flat_labels != ignore_index).sum()
    inv_n_dev = resolve_softcap_device_inv_denom(labels, shift_labels, num_items_in_batch, ignore_index)
    if inv_n_dev is None:
        denom = (
            resolve_softcap_denominator(labels, shift_labels, num_items_in_batch, ignore_index)
            if num_items_in_batch is not None
            else float(valid_count.clamp(min=1).item())
        )
        if denom <= 0.0:
            zero = flat_hidden.sum() * 0.0
            if lm_head_weight.requires_grad:
                zero = zero + lm_head_weight.sum() * 0.0
            return zero.float(), torch.zeros((), device=flat_hidden.device, dtype=torch.float32)
        inv_n_dev = torch.tensor([1.0 / denom], device=flat_hidden.device, dtype=torch.float32)

    loss, correct_sum = _FusedSoftcapCEFn.apply(
        flat_hidden, lm_head_weight, flat_labels, float(softcap), int(ignore_index), inv_n_dev, int(chunk_size)
    )
    token_acc = correct_sum / valid_count.clamp(min=1).to(torch.float32)
    return loss, token_acc

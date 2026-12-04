"""Hopper SM90 Triton FlashAttention kernels for wide-head (head_dim=512) causal attention.

Dispatches two exact-parity paths:
- ``k_eq_v=True`` (e.g., Gemma 4 26B-A4B / 31B global layers where ``key is value``):
  Hopper TMA (``tl.make_tensor_descriptor``) forward + transposed-WGMMA fused ``d_kv = dK + dV``
  backward + preloaded-Q/dO ``dQ`` backward. Beats stock Halo across all lengths 2k..32k.
- ``k_eq_v=False`` (e.g., Gemma 4 E4B / E2B global layers with distinct K and V):
  4x128 split-D forward + GQA-fused ``dV`` / ``dK`` backward + zero-preload ``dQ`` backward.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

from halo.env import env_flag

LOG2E = 1.4426950408889634
WIDE_HEAD_DIM = 512


def wide_head_triton_enabled() -> bool:
    return env_flag("HALO_WIDE_HEAD_TRITON", True)


def _tma_alloc(size: int, alignment: int, stream: int | None):
    return torch.empty(size, device="cuda", dtype=torch.int8)


def _ensure_tma_allocator() -> None:
    if hasattr(triton, "set_allocator"):
        triton.set_allocator(_tma_alloc)


def supports_wide_head_triton(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    if triton is None or not wide_head_triton_enabled() or not query.is_cuda:
        return False
    if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16:
        return False
    if query.shape[-1] != WIDE_HEAD_DIM or key.shape[-1] != WIDE_HEAD_DIM or value.shape[-1] != WIDE_HEAD_DIM:
        return False
    if query.shape[-2] != key.shape[-2] or key.shape[-2] != value.shape[-2]:
        return False
    if query.shape[1] % key.shape[1] != 0 or key.shape[1] != value.shape[1]:
        return False
    major, _ = torch.cuda.get_device_capability(query.device)
    return major >= 9


# ============================================================================
# Shared preprocess
# ============================================================================
if triton is not None:

    @triton.jit
    def _bwd_preprocess_ptr(
        O,  # noqa: E741 - preserve the qualified kernel signature
        DO,
        DELTA,
        stride_ob,
        stride_oh,
        stride_os,
        stride_od,
        stride_dob,
        stride_doh,
        stride_dos,
        stride_dod,
        stride_db,
        stride_dh,
        stride_ds,
        H: tl.constexpr,
        S: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < S
        d0 = tl.arange(0, 256)
        d1 = 256 + d0
        ob = O + b * stride_ob + h * stride_oh
        dob = DO + b * stride_dob + h * stride_doh
        o0 = tl.load(ob + offs_m[:, None] * stride_os + d0[None, :] * stride_od, mask=mask_m[:, None], other=0.0).to(
            tl.float32
        )
        do0 = tl.load(
            dob + offs_m[:, None] * stride_dos + d0[None, :] * stride_dod, mask=mask_m[:, None], other=0.0
        ).to(tl.float32)
        o1 = tl.load(ob + offs_m[:, None] * stride_os + d1[None, :] * stride_od, mask=mask_m[:, None], other=0.0).to(
            tl.float32
        )
        do1 = tl.load(
            dob + offs_m[:, None] * stride_dos + d1[None, :] * stride_dod, mask=mask_m[:, None], other=0.0
        ).to(tl.float32)
        delta = tl.sum(o0 * do0, axis=1) + tl.sum(o1 * do1, axis=1)
        tl.store(DELTA + b * stride_db + h * stride_dh + offs_m * stride_ds, delta, mask=mask_m)


# ============================================================================
# Path A: K == V (Gemma 4 26B-A4B / 31B) — TMA + Transposed-WGMMA + Fused d_kv
# ============================================================================
if triton is not None:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=1),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        ],
        key=["S"],
    )
    @triton.jit
    def _tma_keqv_fwd(
        Q,
        K,
        O,  # noqa: E741 - preserve the qualified kernel signature
        LSE,
        stride_qb,
        stride_qh,
        stride_qs,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_ob,
        stride_oh,
        stride_os,
        stride_lb,
        stride_lh,
        stride_ls,
        H: tl.constexpr,
        G: tl.constexpr,
        S: tl.constexpr,
        SCALE_LOG2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        kvh = h // G
        m_start = pid_m * BLOCK_M
        offs_m = m_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < S

        q_desc = tl.make_tensor_descriptor(
            Q + b * stride_qb + h * stride_qh, shape=[S, 512], strides=[stride_qs, 1], block_shape=[BLOCK_M, 128]
        )
        k_desc = tl.make_tensor_descriptor(
            K + b * stride_kb + kvh * stride_kh, shape=[S, 512], strides=[stride_ks, 1], block_shape=[BLOCK_N, 128]
        )
        o_desc = tl.make_tensor_descriptor(
            O + b * stride_ob + h * stride_oh, shape=[S, 512], strides=[stride_os, 1], block_shape=[BLOCK_M, 128]
        )

        q0 = q_desc.load([m_start, 0])
        q1 = q_desc.load([m_start, 128])
        q2 = q_desc.load([m_start, 256])
        q3 = q_desc.load([m_start, 384])

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc0 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        acc1 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        acc2 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        acc3 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)

        hi = tl.minimum(m_start + BLOCK_M, S)
        for start_n in range(0, m_start, BLOCK_N):
            k0 = k_desc.load([start_n, 0])
            qk = tl.dot(q0, tl.trans(k0))
            k1 = k_desc.load([start_n, 128])
            qk = tl.dot(q1, tl.trans(k1), qk)
            k2 = k_desc.load([start_n, 256])
            qk = tl.dot(q2, tl.trans(k2), qk)
            k3 = k_desc.load([start_n, 384])
            qk = tl.dot(q3, tl.trans(k3), qk)
            qk = qk * SCALE_LOG2
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            acc0 *= alpha[:, None]
            acc1 *= alpha[:, None]
            acc2 *= alpha[:, None]
            acc3 *= alpha[:, None]
            pb = p.to(q0.dtype)
            acc0 = tl.dot(pb, k0, acc0)
            acc1 = tl.dot(pb, k1, acc1)
            acc2 = tl.dot(pb, k2, acc2)
            acc3 = tl.dot(pb, k3, acc3)
            l_i = l_i * alpha + tl.sum(p, 1)
            m_i = m_ij

        for start_n in range(m_start, hi, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            k0 = k_desc.load([start_n, 0])
            qk = tl.dot(q0, tl.trans(k0))
            k1 = k_desc.load([start_n, 128])
            qk = tl.dot(q1, tl.trans(k1), qk)
            k2 = k_desc.load([start_n, 256])
            qk = tl.dot(q2, tl.trans(k2), qk)
            k3 = k_desc.load([start_n, 384])
            qk = tl.dot(q3, tl.trans(k3), qk)
            qk = qk * SCALE_LOG2
            qk = tl.where((offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < S), qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            acc0 *= alpha[:, None]
            acc1 *= alpha[:, None]
            acc2 *= alpha[:, None]
            acc3 *= alpha[:, None]
            pb = p.to(q0.dtype)
            acc0 = tl.dot(pb, k0, acc0)
            acc1 = tl.dot(pb, k1, acc1)
            acc2 = tl.dot(pb, k2, acc2)
            acc3 = tl.dot(pb, k3, acc3)
            l_i = l_i * alpha + tl.sum(p, 1)
            m_i = m_ij

        inv_l = 1.0 / l_i
        o_desc.store([m_start, 0], (acc0 * inv_l[:, None]).to(q0.dtype))
        o_desc.store([m_start, 128], (acc1 * inv_l[:, None]).to(q0.dtype))
        o_desc.store([m_start, 256], (acc2 * inv_l[:, None]).to(q0.dtype))
        o_desc.store([m_start, 384], (acc3 * inv_l[:, None]).to(q0.dtype))
        tl.store(LSE + b * stride_lb + h * stride_lh + offs_m * stride_ls, m_i + tl.math.log2(l_i), mask=mask_m)


if triton is not None:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_N": 64, "BLOCK_M": 32}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_N": 64, "BLOCK_M": 32}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_N": 64, "BLOCK_M": 32}, num_warps=4, num_stages=1),
        ],
        key=["S"],
    )
    @triton.jit
    def _tma_keqv_bwd_dkv(
        Q,
        K,
        DO,
        LSE,
        DELTA,
        DKV_H,
        stride_qb,
        stride_qh,
        stride_qs,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_dob,
        stride_doh,
        stride_dos,
        stride_lb,
        stride_lh,
        stride_ls,
        stride_dkb,
        stride_dkh,
        stride_dks,
        H: tl.constexpr,
        G: tl.constexpr,
        S: tl.constexpr,
        SCALE: tl.constexpr,
        SCALE_LOG2: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        kvh = h // G
        n_start = pid_n * BLOCK_N
        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S

        k_desc = tl.make_tensor_descriptor(
            K + b * stride_kb + kvh * stride_kh, shape=[S, 512], strides=[stride_ks, 1], block_shape=[BLOCK_N, 128]
        )
        q_desc = tl.make_tensor_descriptor(
            Q + b * stride_qb + h * stride_qh, shape=[S, 512], strides=[stride_qs, 1], block_shape=[BLOCK_M, 128]
        )
        do_desc = tl.make_tensor_descriptor(
            DO + b * stride_dob + h * stride_doh, shape=[S, 512], strides=[stride_dos, 1], block_shape=[BLOCK_M, 128]
        )
        dkv_desc = tl.make_tensor_descriptor(
            DKV_H + b * stride_dkb + h * stride_dkh,
            shape=[S, 512],
            strides=[stride_dks, 1],
            block_shape=[BLOCK_N, 128],
        )
        lse_base = LSE + b * stride_lb + h * stride_lh
        delta_base = DELTA + b * stride_lb + h * stride_lh

        k0 = k_desc.load([n_start, 0])
        k1 = k_desc.load([n_start, 128])
        k2 = k_desc.load([n_start, 256])
        k3 = k_desc.load([n_start, 384])

        dkv0 = tl.zeros([BLOCK_N, 128], dtype=tl.float32)
        dkv1 = tl.zeros([BLOCK_N, 128], dtype=tl.float32)
        dkv2 = tl.zeros([BLOCK_N, 128], dtype=tl.float32)
        dkv3 = tl.zeros([BLOCK_N, 128], dtype=tl.float32)

        diag_end = tl.minimum(n_start + BLOCK_N, S)
        m_first = (n_start // BLOCK_M) * BLOCK_M
        next_m = m_first + ((diag_end - m_first + BLOCK_M - 1) // BLOCK_M) * BLOCK_M

        for start_m in range(m_first, diag_end, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < S
            lse = tl.load(lse_base + offs_m * stride_ls, mask=mask_m, other=0.0)
            delta = tl.load(delta_base + offs_m * stride_ls, mask=mask_m, other=0.0)
            q0 = q_desc.load([start_m, 0])
            qk_t = tl.dot(k0, tl.trans(q0))
            q1 = q_desc.load([start_m, 128])
            qk_t = tl.dot(k1, tl.trans(q1), qk_t)
            q2 = q_desc.load([start_m, 256])
            qk_t = tl.dot(k2, tl.trans(q2), qk_t)
            q3 = q_desc.load([start_m, 384])
            qk_t = tl.dot(k3, tl.trans(q3), qk_t)
            p_t = tl.math.exp2(qk_t * SCALE_LOG2 - lse[None, :])
            p_t = tl.where((offs_m[None, :] >= offs_n[:, None]) & mask_m[None, :] & mask_n[:, None], p_t, 0.0)
            do0 = do_desc.load([start_m, 0])
            dp_t = tl.dot(k0, tl.trans(do0))
            do1 = do_desc.load([start_m, 128])
            dp_t = tl.dot(k1, tl.trans(do1), dp_t)
            do2 = do_desc.load([start_m, 256])
            dp_t = tl.dot(k2, tl.trans(do2), dp_t)
            do3 = do_desc.load([start_m, 384])
            dp_t = tl.dot(k3, tl.trans(do3), dp_t)
            p_tb = p_t.to(k0.dtype)
            ds_tb = (p_t * (dp_t - delta[None, :]) * SCALE).to(k0.dtype)
            dkv0 = tl.dot(p_tb, do0, dkv0)
            dkv0 = tl.dot(ds_tb, q0, dkv0)
            dkv1 = tl.dot(p_tb, do1, dkv1)
            dkv1 = tl.dot(ds_tb, q1, dkv1)
            dkv2 = tl.dot(p_tb, do2, dkv2)
            dkv2 = tl.dot(ds_tb, q2, dkv2)
            dkv3 = tl.dot(p_tb, do3, dkv3)
            dkv3 = tl.dot(ds_tb, q3, dkv3)

        for start_m in range(next_m, S, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < S
            lse = tl.load(lse_base + offs_m * stride_ls, mask=mask_m, other=0.0)
            delta = tl.load(delta_base + offs_m * stride_ls, mask=mask_m, other=0.0)
            q0 = q_desc.load([start_m, 0])
            qk_t = tl.dot(k0, tl.trans(q0))
            q1 = q_desc.load([start_m, 128])
            qk_t = tl.dot(k1, tl.trans(q1), qk_t)
            q2 = q_desc.load([start_m, 256])
            qk_t = tl.dot(k2, tl.trans(q2), qk_t)
            q3 = q_desc.load([start_m, 384])
            qk_t = tl.dot(k3, tl.trans(q3), qk_t)
            p_t = tl.math.exp2(qk_t * SCALE_LOG2 - lse[None, :])
            p_t = tl.where(mask_m[None, :] & mask_n[:, None], p_t, 0.0)
            do0 = do_desc.load([start_m, 0])
            dp_t = tl.dot(k0, tl.trans(do0))
            do1 = do_desc.load([start_m, 128])
            dp_t = tl.dot(k1, tl.trans(do1), dp_t)
            do2 = do_desc.load([start_m, 256])
            dp_t = tl.dot(k2, tl.trans(do2), dp_t)
            do3 = do_desc.load([start_m, 384])
            dp_t = tl.dot(k3, tl.trans(do3), dp_t)
            p_tb = p_t.to(k0.dtype)
            ds_tb = (p_t * (dp_t - delta[None, :]) * SCALE).to(k0.dtype)
            dkv0 = tl.dot(p_tb, do0, dkv0)
            dkv0 = tl.dot(ds_tb, q0, dkv0)
            dkv1 = tl.dot(p_tb, do1, dkv1)
            dkv1 = tl.dot(ds_tb, q1, dkv1)
            dkv2 = tl.dot(p_tb, do2, dkv2)
            dkv2 = tl.dot(ds_tb, q2, dkv2)
            dkv3 = tl.dot(p_tb, do3, dkv3)
            dkv3 = tl.dot(ds_tb, q3, dkv3)

        dkv_desc.store([n_start, 0], dkv0.to(k0.dtype))
        dkv_desc.store([n_start, 128], dkv1.to(k0.dtype))
        dkv_desc.store([n_start, 256], dkv2.to(k0.dtype))
        dkv_desc.store([n_start, 384], dkv3.to(k0.dtype))


if triton is not None:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=1),
        ],
        key=["S"],
    )
    @triton.jit
    def _tma_keqv_bwd_dq(
        Q,
        K,
        DO,
        LSE,
        DELTA,
        DQ,
        stride_qb,
        stride_qh,
        stride_qs,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_dob,
        stride_doh,
        stride_dos,
        stride_lb,
        stride_lh,
        stride_ls,
        stride_dqb,
        stride_dqh,
        stride_dqs,
        H: tl.constexpr,
        G: tl.constexpr,
        S: tl.constexpr,
        SCALE: tl.constexpr,
        SCALE_LOG2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        kvh = h // G
        m_start = pid_m * BLOCK_M
        offs_m = m_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < S

        q_desc = tl.make_tensor_descriptor(
            Q + b * stride_qb + h * stride_qh, shape=[S, 512], strides=[stride_qs, 1], block_shape=[BLOCK_M, 128]
        )
        do_desc = tl.make_tensor_descriptor(
            DO + b * stride_dob + h * stride_doh, shape=[S, 512], strides=[stride_dos, 1], block_shape=[BLOCK_M, 128]
        )
        k_desc = tl.make_tensor_descriptor(
            K + b * stride_kb + kvh * stride_kh, shape=[S, 512], strides=[stride_ks, 1], block_shape=[BLOCK_N, 128]
        )
        dq_desc = tl.make_tensor_descriptor(
            DQ + b * stride_dqb + h * stride_dqh, shape=[S, 512], strides=[stride_dqs, 1], block_shape=[BLOCK_M, 128]
        )

        q0 = q_desc.load([m_start, 0])
        q1 = q_desc.load([m_start, 128])
        q2 = q_desc.load([m_start, 256])
        q3 = q_desc.load([m_start, 384])
        do0 = do_desc.load([m_start, 0])
        do1 = do_desc.load([m_start, 128])
        do2 = do_desc.load([m_start, 256])
        do3 = do_desc.load([m_start, 384])
        lse = tl.load(LSE + b * stride_lb + h * stride_lh + offs_m * stride_ls, mask=mask_m, other=0.0)
        delta = tl.load(DELTA + b * stride_lb + h * stride_lh + offs_m * stride_ls, mask=mask_m, other=0.0)

        dq0 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        dq1 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        dq2 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        dq3 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)

        off_end = (m_start // BLOCK_N) * BLOCK_N
        for start_n in range(0, off_end, BLOCK_N):
            k0 = k_desc.load([start_n, 0])
            qk = tl.dot(q0, tl.trans(k0))
            k1 = k_desc.load([start_n, 128])
            qk = tl.dot(q1, tl.trans(k1), qk)
            k2 = k_desc.load([start_n, 256])
            qk = tl.dot(q2, tl.trans(k2), qk)
            k3 = k_desc.load([start_n, 384])
            qk = tl.dot(q3, tl.trans(k3), qk)
            p = tl.math.exp2(qk * SCALE_LOG2 - lse[:, None])
            dp = tl.dot(do0, tl.trans(k0))
            dp = tl.dot(do1, tl.trans(k1), dp)
            dp = tl.dot(do2, tl.trans(k2), dp)
            dp = tl.dot(do3, tl.trans(k3), dp)
            ds = (p * (dp - delta[:, None])).to(q0.dtype)
            dq0 = tl.dot(ds, k0, dq0)
            dq1 = tl.dot(ds, k1, dq1)
            dq2 = tl.dot(ds, k2, dq2)
            dq3 = tl.dot(ds, k3, dq3)

        hi = tl.minimum(m_start + BLOCK_M, S)
        for start_n in range(off_end, hi, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            k0 = k_desc.load([start_n, 0])
            qk = tl.dot(q0, tl.trans(k0))
            k1 = k_desc.load([start_n, 128])
            qk = tl.dot(q1, tl.trans(k1), qk)
            k2 = k_desc.load([start_n, 256])
            qk = tl.dot(q2, tl.trans(k2), qk)
            k3 = k_desc.load([start_n, 384])
            qk = tl.dot(q3, tl.trans(k3), qk)
            p = tl.math.exp2(qk * SCALE_LOG2 - lse[:, None])
            p = tl.where((offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & (offs_n[None, :] < S), p, 0.0)
            dp = tl.dot(do0, tl.trans(k0))
            dp = tl.dot(do1, tl.trans(k1), dp)
            dp = tl.dot(do2, tl.trans(k2), dp)
            dp = tl.dot(do3, tl.trans(k3), dp)
            ds = (p * (dp - delta[:, None])).to(q0.dtype)
            dq0 = tl.dot(ds, k0, dq0)
            dq1 = tl.dot(ds, k1, dq1)
            dq2 = tl.dot(ds, k2, dq2)
            dq3 = tl.dot(ds, k3, dq3)

        dq_desc.store([m_start, 0], (dq0 * SCALE).to(q0.dtype))
        dq_desc.store([m_start, 128], (dq1 * SCALE).to(q0.dtype))
        dq_desc.store([m_start, 256], (dq2 * SCALE).to(q0.dtype))
        dq_desc.store([m_start, 384], (dq3 * SCALE).to(q0.dtype))


# ============================================================================
# Path B: K != V (Gemma 4 E4B / E2B) — Verified v2 4x128 GQA-fused kernels
# ============================================================================
if triton is not None:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=1),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        ],
        key=["S"],
    )
    @triton.jit
    def _kneqv_fwd(
        Q,
        K,
        V,
        O,  # noqa: E741 - preserve the qualified kernel signature
        LSE,
        stride_qb,
        stride_qh,
        stride_qs,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vs,
        stride_vd,
        stride_ob,
        stride_oh,
        stride_os,
        stride_od,
        stride_lb,
        stride_lh,
        stride_ls,
        H: tl.constexpr,
        G: tl.constexpr,
        S: tl.constexpr,
        SCALE_LOG2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        kvh = h // G
        m_start = pid_m * BLOCK_M
        offs_m = m_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < S
        d0 = tl.arange(0, 128)
        d1 = 128 + d0
        d2 = 256 + d0
        d3 = 384 + d0

        q_base = Q + b * stride_qb + h * stride_qh
        q0 = tl.load(q_base + offs_m[:, None] * stride_qs + d0[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        q1 = tl.load(q_base + offs_m[:, None] * stride_qs + d1[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        q2 = tl.load(q_base + offs_m[:, None] * stride_qs + d2[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        q3 = tl.load(q_base + offs_m[:, None] * stride_qs + d3[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        k_base = K + b * stride_kb + kvh * stride_kh
        v_base = V + b * stride_vb + kvh * stride_vh

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc0 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        acc1 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        acc2 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        acc3 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)

        hi = tl.minimum(m_start + BLOCK_M, S)
        for start_n in range(0, m_start, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            qk = tl.dot(q0, tl.load(k_base + d0[:, None] * stride_kd + offs_n[None, :] * stride_ks))
            qk = tl.dot(q1, tl.load(k_base + d1[:, None] * stride_kd + offs_n[None, :] * stride_ks), qk)
            qk = tl.dot(q2, tl.load(k_base + d2[:, None] * stride_kd + offs_n[None, :] * stride_ks), qk)
            qk = tl.dot(q3, tl.load(k_base + d3[:, None] * stride_kd + offs_n[None, :] * stride_ks), qk)
            qk = qk * SCALE_LOG2
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            acc0 *= alpha[:, None]
            acc1 *= alpha[:, None]
            acc2 *= alpha[:, None]
            acc3 *= alpha[:, None]
            pb = p.to(q0.dtype)
            acc0 = tl.dot(pb, tl.load(v_base + offs_n[:, None] * stride_vs + d0[None, :] * stride_vd), acc0)
            acc1 = tl.dot(pb, tl.load(v_base + offs_n[:, None] * stride_vs + d1[None, :] * stride_vd), acc1)
            acc2 = tl.dot(pb, tl.load(v_base + offs_n[:, None] * stride_vs + d2[None, :] * stride_vd), acc2)
            acc3 = tl.dot(pb, tl.load(v_base + offs_n[:, None] * stride_vs + d3[None, :] * stride_vd), acc3)
            l_i = l_i * alpha + tl.sum(p, 1)
            m_i = m_ij

        for start_n in range(m_start, hi, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < S
            qk = tl.dot(
                q0,
                tl.load(
                    k_base + d0[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                ),
            )
            qk = tl.dot(
                q1,
                tl.load(
                    k_base + d1[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                ),
                qk,
            )
            qk = tl.dot(
                q2,
                tl.load(
                    k_base + d2[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                ),
                qk,
            )
            qk = tl.dot(
                q3,
                tl.load(
                    k_base + d3[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                ),
                qk,
            )
            qk = qk * SCALE_LOG2
            qk = tl.where((offs_m[:, None] >= offs_n[None, :]) & mask_n[None, :], qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            acc0 *= alpha[:, None]
            acc1 *= alpha[:, None]
            acc2 *= alpha[:, None]
            acc3 *= alpha[:, None]
            pb = p.to(q0.dtype)
            acc0 = tl.dot(
                pb,
                tl.load(
                    v_base + offs_n[:, None] * stride_vs + d0[None, :] * stride_vd, mask=mask_n[:, None], other=0.0
                ),
                acc0,
            )
            acc1 = tl.dot(
                pb,
                tl.load(
                    v_base + offs_n[:, None] * stride_vs + d1[None, :] * stride_vd, mask=mask_n[:, None], other=0.0
                ),
                acc1,
            )
            acc2 = tl.dot(
                pb,
                tl.load(
                    v_base + offs_n[:, None] * stride_vs + d2[None, :] * stride_vd, mask=mask_n[:, None], other=0.0
                ),
                acc2,
            )
            acc3 = tl.dot(
                pb,
                tl.load(
                    v_base + offs_n[:, None] * stride_vs + d3[None, :] * stride_vd, mask=mask_n[:, None], other=0.0
                ),
                acc3,
            )
            l_i = l_i * alpha + tl.sum(p, 1)
            m_i = m_ij

        inv_l = 1.0 / l_i
        o_base = O + b * stride_ob + h * stride_oh
        tl.store(
            o_base + offs_m[:, None] * stride_os + d0[None, :] * stride_od,
            (acc0 * inv_l[:, None]).to(q0.dtype),
            mask=mask_m[:, None],
        )
        tl.store(
            o_base + offs_m[:, None] * stride_os + d1[None, :] * stride_od,
            (acc1 * inv_l[:, None]).to(q0.dtype),
            mask=mask_m[:, None],
        )
        tl.store(
            o_base + offs_m[:, None] * stride_os + d2[None, :] * stride_od,
            (acc2 * inv_l[:, None]).to(q0.dtype),
            mask=mask_m[:, None],
        )
        tl.store(
            o_base + offs_m[:, None] * stride_os + d3[None, :] * stride_od,
            (acc3 * inv_l[:, None]).to(q0.dtype),
            mask=mask_m[:, None],
        )
        tl.store(LSE + b * stride_lb + h * stride_lh + offs_m * stride_ls, m_i + tl.math.log2(l_i), mask=mask_m)


if triton is not None:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=1),
        ],
        key=["S"],
    )
    @triton.jit
    def _kneqv_bwd_dv_gqa(
        Q,
        K,
        DO,
        LSE,
        DV,
        stride_qb,
        stride_qh,
        stride_qs,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_kd,
        stride_dob,
        stride_doh,
        stride_dos,
        stride_dod,
        stride_lb,
        stride_lh,
        stride_ls,
        stride_dvb,
        stride_dvh,
        stride_dvs,
        stride_dvd,
        KV_H: tl.constexpr,
        G: tl.constexpr,
        S: tl.constexpr,
        SCALE_LOG2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bkvh = tl.program_id(1)
        b = pid_bkvh // KV_H
        kvh = pid_bkvh % KV_H
        n_start = pid_n * BLOCK_N
        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S
        d0 = tl.arange(0, 128)
        d1 = 128 + d0
        d2 = 256 + d0
        d3 = 384 + d0

        k_base = K + b * stride_kb + kvh * stride_kh
        dv0 = tl.zeros([BLOCK_N, 128], dtype=tl.float32)
        dv1 = tl.zeros([BLOCK_N, 128], dtype=tl.float32)
        dv2 = tl.zeros([BLOCK_N, 128], dtype=tl.float32)
        dv3 = tl.zeros([BLOCK_N, 128], dtype=tl.float32)

        diag_end = tl.minimum(n_start + BLOCK_N, S)
        m_first = (n_start // BLOCK_M) * BLOCK_M
        next_m = m_first + ((diag_end - m_first + BLOCK_M - 1) // BLOCK_M) * BLOCK_M

        for g in range(0, G):
            h = kvh * G + g
            q_base = Q + b * stride_qb + h * stride_qh
            do_base = DO + b * stride_dob + h * stride_doh
            lse_base = LSE + b * stride_lb + h * stride_lh

            for start_m in range(m_first, diag_end, BLOCK_M):
                offs_m = start_m + tl.arange(0, BLOCK_M)
                mask_m = offs_m < S
                lse = tl.load(lse_base + offs_m * stride_ls, mask=mask_m, other=0.0)
                qk = tl.dot(
                    tl.load(
                        q_base + offs_m[:, None] * stride_qs + d0[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                    ),
                    tl.load(
                        k_base + d0[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                    ),
                )
                qk = tl.dot(
                    tl.load(
                        q_base + offs_m[:, None] * stride_qs + d1[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                    ),
                    tl.load(
                        k_base + d1[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                    ),
                    qk,
                )
                qk = tl.dot(
                    tl.load(
                        q_base + offs_m[:, None] * stride_qs + d2[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                    ),
                    tl.load(
                        k_base + d2[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                    ),
                    qk,
                )
                qk = tl.dot(
                    tl.load(
                        q_base + offs_m[:, None] * stride_qs + d3[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                    ),
                    tl.load(
                        k_base + d3[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                    ),
                    qk,
                )
                p = tl.math.exp2(qk * SCALE_LOG2 - lse[:, None])
                p = tl.where((offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :], p, 0.0)
                p_t = tl.trans(p.to(tl.bfloat16))
                dv0 = tl.dot(
                    p_t,
                    tl.load(
                        do_base + offs_m[:, None] * stride_dos + d0[None, :] * stride_dod,
                        mask=mask_m[:, None],
                        other=0.0,
                    ),
                    dv0,
                )
                dv1 = tl.dot(
                    p_t,
                    tl.load(
                        do_base + offs_m[:, None] * stride_dos + d1[None, :] * stride_dod,
                        mask=mask_m[:, None],
                        other=0.0,
                    ),
                    dv1,
                )
                dv2 = tl.dot(
                    p_t,
                    tl.load(
                        do_base + offs_m[:, None] * stride_dos + d2[None, :] * stride_dod,
                        mask=mask_m[:, None],
                        other=0.0,
                    ),
                    dv2,
                )
                dv3 = tl.dot(
                    p_t,
                    tl.load(
                        do_base + offs_m[:, None] * stride_dos + d3[None, :] * stride_dod,
                        mask=mask_m[:, None],
                        other=0.0,
                    ),
                    dv3,
                )

            for start_m in range(next_m, S, BLOCK_M):
                offs_m = start_m + tl.arange(0, BLOCK_M)
                mask_m = offs_m < S
                lse = tl.load(lse_base + offs_m * stride_ls, mask=mask_m, other=0.0)
                qk = tl.dot(
                    tl.load(
                        q_base + offs_m[:, None] * stride_qs + d0[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                    ),
                    tl.load(
                        k_base + d0[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                    ),
                )
                qk = tl.dot(
                    tl.load(
                        q_base + offs_m[:, None] * stride_qs + d1[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                    ),
                    tl.load(
                        k_base + d1[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                    ),
                    qk,
                )
                qk = tl.dot(
                    tl.load(
                        q_base + offs_m[:, None] * stride_qs + d2[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                    ),
                    tl.load(
                        k_base + d2[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                    ),
                    qk,
                )
                qk = tl.dot(
                    tl.load(
                        q_base + offs_m[:, None] * stride_qs + d3[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                    ),
                    tl.load(
                        k_base + d3[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                    ),
                    qk,
                )
                p = tl.math.exp2(qk * SCALE_LOG2 - lse[:, None])
                p = tl.where(mask_m[:, None] & mask_n[None, :], p, 0.0)
                p_t = tl.trans(p.to(tl.bfloat16))
                dv0 = tl.dot(
                    p_t,
                    tl.load(
                        do_base + offs_m[:, None] * stride_dos + d0[None, :] * stride_dod,
                        mask=mask_m[:, None],
                        other=0.0,
                    ),
                    dv0,
                )
                dv1 = tl.dot(
                    p_t,
                    tl.load(
                        do_base + offs_m[:, None] * stride_dos + d1[None, :] * stride_dod,
                        mask=mask_m[:, None],
                        other=0.0,
                    ),
                    dv1,
                )
                dv2 = tl.dot(
                    p_t,
                    tl.load(
                        do_base + offs_m[:, None] * stride_dos + d2[None, :] * stride_dod,
                        mask=mask_m[:, None],
                        other=0.0,
                    ),
                    dv2,
                )
                dv3 = tl.dot(
                    p_t,
                    tl.load(
                        do_base + offs_m[:, None] * stride_dos + d3[None, :] * stride_dod,
                        mask=mask_m[:, None],
                        other=0.0,
                    ),
                    dv3,
                )

        dv_base = DV + b * stride_dvb + kvh * stride_dvh
        tl.store(
            dv_base + offs_n[:, None] * stride_dvs + d0[None, :] * stride_dvd,
            dv0.to(tl.bfloat16),
            mask=mask_n[:, None],
        )
        tl.store(
            dv_base + offs_n[:, None] * stride_dvs + d1[None, :] * stride_dvd,
            dv1.to(tl.bfloat16),
            mask=mask_n[:, None],
        )
        tl.store(
            dv_base + offs_n[:, None] * stride_dvs + d2[None, :] * stride_dvd,
            dv2.to(tl.bfloat16),
            mask=mask_n[:, None],
        )
        tl.store(
            dv_base + offs_n[:, None] * stride_dvs + d3[None, :] * stride_dvd,
            dv3.to(tl.bfloat16),
            mask=mask_n[:, None],
        )


if triton is not None:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=8, num_stages=1),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        ],
        key=["S"],
    )
    @triton.jit
    def _kneqv_bwd_dk_gqa(
        Q,
        K,
        V,
        DO,
        LSE,
        DELTA,
        DK,
        stride_qb,
        stride_qh,
        stride_qs,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vs,
        stride_vd,
        stride_dob,
        stride_doh,
        stride_dos,
        stride_dod,
        stride_lb,
        stride_lh,
        stride_ls,
        stride_dkb,
        stride_dkh,
        stride_dks,
        stride_dkd,
        KV_H: tl.constexpr,
        G: tl.constexpr,
        S: tl.constexpr,
        SCALE: tl.constexpr,
        SCALE_LOG2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bkvh = tl.program_id(1)
        b = pid_bkvh // KV_H
        kvh = pid_bkvh % KV_H
        n_start = pid_n * BLOCK_N
        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S
        d0 = tl.arange(0, 128)
        d1 = 128 + d0
        d2 = 256 + d0
        d3 = 384 + d0

        k_base = K + b * stride_kb + kvh * stride_kh
        v_base = V + b * stride_vb + kvh * stride_vh
        dk0 = tl.zeros([BLOCK_N, 128], dtype=tl.float32)
        dk1 = tl.zeros([BLOCK_N, 128], dtype=tl.float32)
        dk2 = tl.zeros([BLOCK_N, 128], dtype=tl.float32)
        dk3 = tl.zeros([BLOCK_N, 128], dtype=tl.float32)

        diag_end = tl.minimum(n_start + BLOCK_N, S)
        m_first = (n_start // BLOCK_M) * BLOCK_M
        next_m = m_first + ((diag_end - m_first + BLOCK_M - 1) // BLOCK_M) * BLOCK_M

        for g in range(0, G):
            h = kvh * G + g
            q_base = Q + b * stride_qb + h * stride_qh
            do_base = DO + b * stride_dob + h * stride_doh
            lse_base = LSE + b * stride_lb + h * stride_lh
            delta_base = DELTA + b * stride_lb + h * stride_lh

            for start_m in range(m_first, diag_end, BLOCK_M):
                offs_m = start_m + tl.arange(0, BLOCK_M)
                mask_m = offs_m < S
                lse = tl.load(lse_base + offs_m * stride_ls, mask=mask_m, other=0.0)
                delta = tl.load(delta_base + offs_m * stride_ls, mask=mask_m, other=0.0)
                q0 = tl.load(
                    q_base + offs_m[:, None] * stride_qs + d0[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                )
                qk = tl.dot(
                    q0,
                    tl.load(
                        k_base + d0[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                    ),
                )
                q1 = tl.load(
                    q_base + offs_m[:, None] * stride_qs + d1[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                )
                qk = tl.dot(
                    q1,
                    tl.load(
                        k_base + d1[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                    ),
                    qk,
                )
                q2 = tl.load(
                    q_base + offs_m[:, None] * stride_qs + d2[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                )
                qk = tl.dot(
                    q2,
                    tl.load(
                        k_base + d2[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                    ),
                    qk,
                )
                q3 = tl.load(
                    q_base + offs_m[:, None] * stride_qs + d3[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                )
                qk = tl.dot(
                    q3,
                    tl.load(
                        k_base + d3[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                    ),
                    qk,
                )
                p = tl.math.exp2(qk * SCALE_LOG2 - lse[:, None])
                p = tl.where((offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :], p, 0.0)
                dp = tl.dot(
                    tl.load(
                        do_base + offs_m[:, None] * stride_dos + d0[None, :] * stride_dod,
                        mask=mask_m[:, None],
                        other=0.0,
                    ),
                    tl.load(
                        v_base + d0[:, None] * stride_vd + offs_n[None, :] * stride_vs, mask=mask_n[None, :], other=0.0
                    ),
                )
                dp = tl.dot(
                    tl.load(
                        do_base + offs_m[:, None] * stride_dos + d1[None, :] * stride_dod,
                        mask=mask_m[:, None],
                        other=0.0,
                    ),
                    tl.load(
                        v_base + d1[:, None] * stride_vd + offs_n[None, :] * stride_vs, mask=mask_n[None, :], other=0.0
                    ),
                    dp,
                )
                dp = tl.dot(
                    tl.load(
                        do_base + offs_m[:, None] * stride_dos + d2[None, :] * stride_dod,
                        mask=mask_m[:, None],
                        other=0.0,
                    ),
                    tl.load(
                        v_base + d2[:, None] * stride_vd + offs_n[None, :] * stride_vs, mask=mask_n[None, :], other=0.0
                    ),
                    dp,
                )
                dp = tl.dot(
                    tl.load(
                        do_base + offs_m[:, None] * stride_dos + d3[None, :] * stride_dod,
                        mask=mask_m[:, None],
                        other=0.0,
                    ),
                    tl.load(
                        v_base + d3[:, None] * stride_vd + offs_n[None, :] * stride_vs, mask=mask_n[None, :], other=0.0
                    ),
                    dp,
                )
                ds_t = tl.trans((p * (dp - delta[:, None])).to(tl.bfloat16))
                dk0 = tl.dot(ds_t, q0, dk0)
                dk1 = tl.dot(ds_t, q1, dk1)
                dk2 = tl.dot(ds_t, q2, dk2)
                dk3 = tl.dot(ds_t, q3, dk3)

            for start_m in range(next_m, S, BLOCK_M):
                offs_m = start_m + tl.arange(0, BLOCK_M)
                mask_m = offs_m < S
                lse = tl.load(lse_base + offs_m * stride_ls, mask=mask_m, other=0.0)
                delta = tl.load(delta_base + offs_m * stride_ls, mask=mask_m, other=0.0)
                q0 = tl.load(
                    q_base + offs_m[:, None] * stride_qs + d0[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                )
                qk = tl.dot(
                    q0,
                    tl.load(
                        k_base + d0[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                    ),
                )
                q1 = tl.load(
                    q_base + offs_m[:, None] * stride_qs + d1[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                )
                qk = tl.dot(
                    q1,
                    tl.load(
                        k_base + d1[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                    ),
                    qk,
                )
                q2 = tl.load(
                    q_base + offs_m[:, None] * stride_qs + d2[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                )
                qk = tl.dot(
                    q2,
                    tl.load(
                        k_base + d2[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                    ),
                    qk,
                )
                q3 = tl.load(
                    q_base + offs_m[:, None] * stride_qs + d3[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                )
                qk = tl.dot(
                    q3,
                    tl.load(
                        k_base + d3[:, None] * stride_kd + offs_n[None, :] * stride_ks, mask=mask_n[None, :], other=0.0
                    ),
                    qk,
                )
                p = tl.math.exp2(qk * SCALE_LOG2 - lse[:, None])
                p = tl.where(mask_m[:, None] & mask_n[None, :], p, 0.0)
                dp = tl.dot(
                    tl.load(
                        do_base + offs_m[:, None] * stride_dos + d0[None, :] * stride_dod,
                        mask=mask_m[:, None],
                        other=0.0,
                    ),
                    tl.load(
                        v_base + d0[:, None] * stride_vd + offs_n[None, :] * stride_vs, mask=mask_n[None, :], other=0.0
                    ),
                )
                dp = tl.dot(
                    tl.load(
                        do_base + offs_m[:, None] * stride_dos + d1[None, :] * stride_dod,
                        mask=mask_m[:, None],
                        other=0.0,
                    ),
                    tl.load(
                        v_base + d1[:, None] * stride_vd + offs_n[None, :] * stride_vs, mask=mask_n[None, :], other=0.0
                    ),
                    dp,
                )
                dp = tl.dot(
                    tl.load(
                        do_base + offs_m[:, None] * stride_dos + d2[None, :] * stride_dod,
                        mask=mask_m[:, None],
                        other=0.0,
                    ),
                    tl.load(
                        v_base + d2[:, None] * stride_vd + offs_n[None, :] * stride_vs, mask=mask_n[None, :], other=0.0
                    ),
                    dp,
                )
                dp = tl.dot(
                    tl.load(
                        do_base + offs_m[:, None] * stride_dos + d3[None, :] * stride_dod,
                        mask=mask_m[:, None],
                        other=0.0,
                    ),
                    tl.load(
                        v_base + d3[:, None] * stride_vd + offs_n[None, :] * stride_vs, mask=mask_n[None, :], other=0.0
                    ),
                    dp,
                )
                ds_t = tl.trans((p * (dp - delta[:, None])).to(tl.bfloat16))
                dk0 = tl.dot(ds_t, q0, dk0)
                dk1 = tl.dot(ds_t, q1, dk1)
                dk2 = tl.dot(ds_t, q2, dk2)
                dk3 = tl.dot(ds_t, q3, dk3)

        dk_base = DK + b * stride_dkb + kvh * stride_dkh
        tl.store(
            dk_base + offs_n[:, None] * stride_dks + d0[None, :] * stride_dkd,
            (dk0 * SCALE).to(tl.bfloat16),
            mask=mask_n[:, None],
        )
        tl.store(
            dk_base + offs_n[:, None] * stride_dks + d1[None, :] * stride_dkd,
            (dk1 * SCALE).to(tl.bfloat16),
            mask=mask_n[:, None],
        )
        tl.store(
            dk_base + offs_n[:, None] * stride_dks + d2[None, :] * stride_dkd,
            (dk2 * SCALE).to(tl.bfloat16),
            mask=mask_n[:, None],
        )
        tl.store(
            dk_base + offs_n[:, None] * stride_dks + d3[None, :] * stride_dkd,
            (dk3 * SCALE).to(tl.bfloat16),
            mask=mask_n[:, None],
        )


if triton is not None:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=8, num_stages=1),
        ],
        key=["S"],
    )
    @triton.jit
    def _kneqv_bwd_dq(
        Q,
        K,
        V,
        DO,
        LSE,
        DELTA,
        DQ,
        stride_qb,
        stride_qh,
        stride_qs,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vs,
        stride_vd,
        stride_dob,
        stride_doh,
        stride_dos,
        stride_dod,
        stride_lb,
        stride_lh,
        stride_ls,
        stride_dqb,
        stride_dqh,
        stride_dqs,
        stride_dqd,
        H: tl.constexpr,
        G: tl.constexpr,
        S: tl.constexpr,
        SCALE: tl.constexpr,
        SCALE_LOG2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        kvh = h // G
        m_start = pid_m * BLOCK_M
        offs_m = m_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < S
        d0 = tl.arange(0, 128)
        d1 = 128 + d0
        d2 = 256 + d0
        d3 = 384 + d0

        q_base = Q + b * stride_qb + h * stride_qh
        do_base = DO + b * stride_dob + h * stride_doh
        k_base = K + b * stride_kb + kvh * stride_kh
        v_base = V + b * stride_vb + kvh * stride_vh
        lse = tl.load(LSE + b * stride_lb + h * stride_lh + offs_m * stride_ls, mask=mask_m, other=0.0)
        delta = tl.load(DELTA + b * stride_lb + h * stride_lh + offs_m * stride_ls, mask=mask_m, other=0.0)

        dq0 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        dq1 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        dq2 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        dq3 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)

        off_end = (m_start // BLOCK_N) * BLOCK_N
        for start_n in range(0, off_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            k0 = tl.load(k_base + offs_n[:, None] * stride_ks + d0[None, :] * stride_kd)
            qk = tl.dot(
                tl.load(
                    q_base + offs_m[:, None] * stride_qs + d0[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                ),
                tl.trans(k0),
            )
            k1 = tl.load(k_base + offs_n[:, None] * stride_ks + d1[None, :] * stride_kd)
            qk = tl.dot(
                tl.load(
                    q_base + offs_m[:, None] * stride_qs + d1[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                ),
                tl.trans(k1),
                qk,
            )
            k2 = tl.load(k_base + offs_n[:, None] * stride_ks + d2[None, :] * stride_kd)
            qk = tl.dot(
                tl.load(
                    q_base + offs_m[:, None] * stride_qs + d2[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                ),
                tl.trans(k2),
                qk,
            )
            k3 = tl.load(k_base + offs_n[:, None] * stride_ks + d3[None, :] * stride_kd)
            qk = tl.dot(
                tl.load(
                    q_base + offs_m[:, None] * stride_qs + d3[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                ),
                tl.trans(k3),
                qk,
            )
            p = tl.math.exp2(qk * SCALE_LOG2 - lse[:, None])
            dp = tl.dot(
                tl.load(
                    do_base + offs_m[:, None] * stride_dos + d0[None, :] * stride_dod, mask=mask_m[:, None], other=0.0
                ),
                tl.load(v_base + d0[:, None] * stride_vd + offs_n[None, :] * stride_vs),
            )
            dp = tl.dot(
                tl.load(
                    do_base + offs_m[:, None] * stride_dos + d1[None, :] * stride_dod, mask=mask_m[:, None], other=0.0
                ),
                tl.load(v_base + d1[:, None] * stride_vd + offs_n[None, :] * stride_vs),
                dp,
            )
            dp = tl.dot(
                tl.load(
                    do_base + offs_m[:, None] * stride_dos + d2[None, :] * stride_dod, mask=mask_m[:, None], other=0.0
                ),
                tl.load(v_base + d2[:, None] * stride_vd + offs_n[None, :] * stride_vs),
                dp,
            )
            dp = tl.dot(
                tl.load(
                    do_base + offs_m[:, None] * stride_dos + d3[None, :] * stride_dod, mask=mask_m[:, None], other=0.0
                ),
                tl.load(v_base + d3[:, None] * stride_vd + offs_n[None, :] * stride_vs),
                dp,
            )
            ds = (p * (dp - delta[:, None])).to(tl.bfloat16)
            dq0 = tl.dot(ds, k0, dq0)
            dq1 = tl.dot(ds, k1, dq1)
            dq2 = tl.dot(ds, k2, dq2)
            dq3 = tl.dot(ds, k3, dq3)

        hi = tl.minimum(m_start + BLOCK_M, S)
        for start_n in range(off_end, hi, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < S
            k0 = tl.load(
                k_base + offs_n[:, None] * stride_ks + d0[None, :] * stride_kd, mask=mask_n[:, None], other=0.0
            )
            qk = tl.dot(
                tl.load(
                    q_base + offs_m[:, None] * stride_qs + d0[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                ),
                tl.trans(k0),
            )
            k1 = tl.load(
                k_base + offs_n[:, None] * stride_ks + d1[None, :] * stride_kd, mask=mask_n[:, None], other=0.0
            )
            qk = tl.dot(
                tl.load(
                    q_base + offs_m[:, None] * stride_qs + d1[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                ),
                tl.trans(k1),
                qk,
            )
            k2 = tl.load(
                k_base + offs_n[:, None] * stride_ks + d2[None, :] * stride_kd, mask=mask_n[:, None], other=0.0
            )
            qk = tl.dot(
                tl.load(
                    q_base + offs_m[:, None] * stride_qs + d2[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                ),
                tl.trans(k2),
                qk,
            )
            k3 = tl.load(
                k_base + offs_n[:, None] * stride_ks + d3[None, :] * stride_kd, mask=mask_n[:, None], other=0.0
            )
            qk = tl.dot(
                tl.load(
                    q_base + offs_m[:, None] * stride_qs + d3[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
                ),
                tl.trans(k3),
                qk,
            )
            p = tl.math.exp2(qk * SCALE_LOG2 - lse[:, None])
            p = tl.where((offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :], p, 0.0)
            dp = tl.dot(
                tl.load(
                    do_base + offs_m[:, None] * stride_dos + d0[None, :] * stride_dod, mask=mask_m[:, None], other=0.0
                ),
                tl.load(
                    v_base + d0[:, None] * stride_vd + offs_n[None, :] * stride_vs, mask=mask_n[None, :], other=0.0
                ),
            )
            dp = tl.dot(
                tl.load(
                    do_base + offs_m[:, None] * stride_dos + d1[None, :] * stride_dod, mask=mask_m[:, None], other=0.0
                ),
                tl.load(
                    v_base + d1[:, None] * stride_vd + offs_n[None, :] * stride_vs, mask=mask_n[None, :], other=0.0
                ),
                dp,
            )
            dp = tl.dot(
                tl.load(
                    do_base + offs_m[:, None] * stride_dos + d2[None, :] * stride_dod, mask=mask_m[:, None], other=0.0
                ),
                tl.load(
                    v_base + d2[:, None] * stride_vd + offs_n[None, :] * stride_vs, mask=mask_n[None, :], other=0.0
                ),
                dp,
            )
            dp = tl.dot(
                tl.load(
                    do_base + offs_m[:, None] * stride_dos + d3[None, :] * stride_dod, mask=mask_m[:, None], other=0.0
                ),
                tl.load(
                    v_base + d3[:, None] * stride_vd + offs_n[None, :] * stride_vs, mask=mask_n[None, :], other=0.0
                ),
                dp,
            )
            ds = (p * (dp - delta[:, None])).to(tl.bfloat16)
            dq0 = tl.dot(ds, k0, dq0)
            dq1 = tl.dot(ds, k1, dq1)
            dq2 = tl.dot(ds, k2, dq2)
            dq3 = tl.dot(ds, k3, dq3)

        dq_base = DQ + b * stride_dqb + h * stride_dqh
        tl.store(
            dq_base + offs_m[:, None] * stride_dqs + d0[None, :] * stride_dqd,
            (dq0 * SCALE).to(tl.bfloat16),
            mask=mask_m[:, None],
        )
        tl.store(
            dq_base + offs_m[:, None] * stride_dqs + d1[None, :] * stride_dqd,
            (dq1 * SCALE).to(tl.bfloat16),
            mask=mask_m[:, None],
        )
        tl.store(
            dq_base + offs_m[:, None] * stride_dqs + d2[None, :] * stride_dqd,
            (dq2 * SCALE).to(tl.bfloat16),
            mask=mask_m[:, None],
        )
        tl.store(
            dq_base + offs_m[:, None] * stride_dqs + d3[None, :] * stride_dqd,
            (dq3 * SCALE).to(tl.bfloat16),
            mask=mask_m[:, None],
        )


class _WideHeadKEqVFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, scale: float) -> torch.Tensor:
        _ensure_tma_allocator()
        qc = q.contiguous()
        kc = k.contiguous()
        B, H, S, _ = qc.shape
        KV_H = kc.shape[1]
        G = H // KV_H
        o = torch.empty_like(qc)
        lse = torch.empty((B, H, S), device=qc.device, dtype=torch.float32)
        _tma_keqv_fwd[lambda m: (triton.cdiv(S, m["BLOCK_M"]), B * H)](
            qc,
            kc,
            o,
            lse,
            qc.stride(0),
            qc.stride(1),
            qc.stride(2),
            kc.stride(0),
            kc.stride(1),
            kc.stride(2),
            o.stride(0),
            o.stride(1),
            o.stride(2),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            H=H,
            G=G,
            S=S,
            SCALE_LOG2=scale * LOG2E,
        )
        ctx.save_for_backward(qc, kc, o, lse)
        ctx.scale = scale
        return o

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        _ensure_tma_allocator()
        q, k, o, lse = ctx.saved_tensors
        do = do.contiguous()
        B, H, S, D = q.shape
        KV_H = k.shape[1]
        G = H // KV_H
        scale = ctx.scale

        delta = torch.empty((B, H, S), device=q.device, dtype=torch.float32)
        _bwd_preprocess_ptr[(triton.cdiv(S, 64), B * H)](
            o,
            do,
            delta,
            o.stride(0),
            o.stride(1),
            o.stride(2),
            o.stride(3),
            do.stride(0),
            do.stride(1),
            do.stride(2),
            do.stride(3),
            delta.stride(0),
            delta.stride(1),
            delta.stride(2),
            H=H,
            S=S,
            BLOCK_M=64,
        )

        dk = None
        if ctx.needs_input_grad[1]:
            dkv_h = torch.empty_like(q)
            _tma_keqv_bwd_dkv[lambda m: (triton.cdiv(S, m["BLOCK_N"]), B * H)](
                q,
                k,
                do,
                lse,
                delta,
                dkv_h,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                do.stride(0),
                do.stride(1),
                do.stride(2),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                dkv_h.stride(0),
                dkv_h.stride(1),
                dkv_h.stride(2),
                H=H,
                G=G,
                S=S,
                SCALE=scale,
                SCALE_LOG2=scale * LOG2E,
            )
            dk = dkv_h.view(B, KV_H, G, S, D).sum(dim=2, dtype=torch.float32).to(k.dtype) if G > 1 else dkv_h

        dq = None
        if ctx.needs_input_grad[0]:
            dq = torch.empty_like(q)
            _tma_keqv_bwd_dq[lambda m: (triton.cdiv(S, m["BLOCK_M"]), B * H)](
                q,
                k,
                do,
                lse,
                delta,
                dq,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                do.stride(0),
                do.stride(1),
                do.stride(2),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                dq.stride(0),
                dq.stride(1),
                dq.stride(2),
                H=H,
                G=G,
                S=S,
                SCALE=scale,
                SCALE_LOG2=scale * LOG2E,
            )
        return dq, dk, None


class _WideHeadKNeqVFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
        B, H, S, _ = qc.shape
        KV_H = kc.shape[1]
        G = H // KV_H
        o = torch.empty_like(qc)
        lse = torch.empty((B, H, S), device=qc.device, dtype=torch.float32)
        _kneqv_fwd[lambda m: (triton.cdiv(S, m["BLOCK_M"]), B * H)](
            qc,
            kc,
            vc,
            o,
            lse,
            qc.stride(0),
            qc.stride(1),
            qc.stride(2),
            qc.stride(3),
            kc.stride(0),
            kc.stride(1),
            kc.stride(2),
            kc.stride(3),
            vc.stride(0),
            vc.stride(1),
            vc.stride(2),
            vc.stride(3),
            o.stride(0),
            o.stride(1),
            o.stride(2),
            o.stride(3),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            H=H,
            G=G,
            S=S,
            SCALE_LOG2=scale * LOG2E,
        )
        ctx.save_for_backward(qc, kc, vc, o, lse)
        ctx.scale = scale
        return o

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        q, k, v, o, lse = ctx.saved_tensors
        do = do.contiguous()
        B, H, S, _ = q.shape
        KV_H = k.shape[1]
        G = H // KV_H
        scale = ctx.scale

        delta = torch.empty((B, H, S), device=q.device, dtype=torch.float32)
        _bwd_preprocess_ptr[(triton.cdiv(S, 64), B * H)](
            o,
            do,
            delta,
            o.stride(0),
            o.stride(1),
            o.stride(2),
            o.stride(3),
            do.stride(0),
            do.stride(1),
            do.stride(2),
            do.stride(3),
            delta.stride(0),
            delta.stride(1),
            delta.stride(2),
            H=H,
            S=S,
            BLOCK_M=64,
        )

        dv = None
        if ctx.needs_input_grad[2]:
            dv = torch.empty_like(v)
            _kneqv_bwd_dv_gqa[lambda m: (triton.cdiv(S, m["BLOCK_N"]), B * KV_H)](
                q,
                k,
                do,
                lse,
                dv,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                q.stride(3),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                k.stride(3),
                do.stride(0),
                do.stride(1),
                do.stride(2),
                do.stride(3),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                dv.stride(0),
                dv.stride(1),
                dv.stride(2),
                dv.stride(3),
                KV_H=KV_H,
                G=G,
                S=S,
                SCALE_LOG2=scale * LOG2E,
            )

        dk = None
        if ctx.needs_input_grad[1]:
            dk = torch.empty_like(k)
            _kneqv_bwd_dk_gqa[lambda m: (triton.cdiv(S, m["BLOCK_N"]), B * KV_H)](
                q,
                k,
                v,
                do,
                lse,
                delta,
                dk,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                q.stride(3),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                k.stride(3),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                v.stride(3),
                do.stride(0),
                do.stride(1),
                do.stride(2),
                do.stride(3),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                dk.stride(0),
                dk.stride(1),
                dk.stride(2),
                dk.stride(3),
                KV_H=KV_H,
                G=G,
                S=S,
                SCALE=scale,
                SCALE_LOG2=scale * LOG2E,
            )

        dq = None
        if ctx.needs_input_grad[0]:
            dq = torch.empty_like(q)
            _kneqv_bwd_dq[lambda m: (triton.cdiv(S, m["BLOCK_M"]), B * H)](
                q,
                k,
                v,
                do,
                lse,
                delta,
                dq,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                q.stride(3),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                k.stride(3),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                v.stride(3),
                do.stride(0),
                do.stride(1),
                do.stride(2),
                do.stride(3),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                dq.stride(0),
                dq.stride(1),
                dq.stride(2),
                dq.stride(3),
                H=H,
                G=G,
                S=S,
                SCALE=scale,
                SCALE_LOG2=scale * LOG2E,
            )
        return dq, dk, dv, None


def wide_head_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Returns ``[B, S, H, D]`` matching Halo's ``sdpa_flex_sliding`` output layout."""
    if key is value and hasattr(tl, "make_tensor_descriptor"):
        out = _WideHeadKEqVFn.apply(query, key, scale)
    else:
        out = _WideHeadKNeqVFn.apply(query, key, value, scale)
    return out.transpose(1, 2).contiguous()

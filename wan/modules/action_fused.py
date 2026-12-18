"""Fused Triton kernels and batched forward for ActionModule (Stage-1 Teacher-Forcing).

Eliminates:
  - Sequential clean/noisy ActionModule calls (batches clean+noisy as B_eff=2*B)
  - Duplicate keyboard_embed / keyboard_attn_kv computation for clean & noisy
  - 21-slice Python loops + torch.stack for group_mouse / group_keyboard
  - [B, TS, C] -> [B*S, T, C] rearrange copy and [B*S, T, 1536+24] torch.cat copy
    via exact algebraic split of mouse_mlp[0] (restoring K=1536 alignment)
  - Broadcast add + GELU(tanh) intermediate buffer via fused Triton kernel
  - All 120 ActionModule flex_attention calls (T=21 padded to 32), 880x keyboard KV
    materialization, QK-RMSNorm, RoPE, and head/spatial transposes via fused Triton
    mouse & keyboard temporal attention kernels (zero atomics, fixed-order reductions).
"""
import math
import os
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Fused broadcast-add + GELU(approximate='tanh') for mouse_mlp[0] + [1]
# ---------------------------------------------------------------------------
# Forward:  y[b_eff, t, s, c] = gelu_tanh(h_img[b_eff, t, s, c] + h_mouse[b_eff % B, t, c])
# Backward: d_img = dy * dgelu(z); d_mouse[b, t, c] = sum_{rep, s} d_img[rep*B+b, t, s, c]
# Deterministic reduction over S without atomics (each CTA reduces one (b_eff, t, c_block)).

@triton.jit
def _bcast_add_gelu_tanh_fwd_kernel(
    Himg_ptr, Hmouse_ptr, Out_ptr,
    B_orig: tl.constexpr, B_eff: tl.constexpr, T: tl.constexpr, S: tl.constexpr, C: tl.constexpr,
    BLOCK_S: tl.constexpr, BLOCK_C: tl.constexpr,
):
    # Grid: (B_eff * T * cdiv(S, BLOCK_S), cdiv(C, BLOCK_C))
    pid0 = tl.program_id(0)
    pid_c = tl.program_id(1)
    s_tiles = tl.cdiv(S, BLOCK_S)
    s_tile = pid0 % s_tiles
    rem = pid0 // s_tiles
    t = rem % T
    b_eff = rem // T
    b_orig = b_eff % B_orig

    offs_s = s_tile * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_s = offs_s < S
    mask_c = offs_c < C
    mask = mask_s[:, None] & mask_c[None, :]

    m_ptrs = Hmouse_ptr + (b_orig * T + t) * C + offs_c
    hm = tl.load(m_ptrs, mask=mask_c, other=0.0).to(tl.float32)

    base = (b_eff * T + t) * S * C
    img_ptrs = Himg_ptr + base + offs_s[:, None] * C + offs_c[None, :]
    hi = tl.load(img_ptrs, mask=mask, other=0.0).to(tl.float32)

    # Match bf16 add rounding boundary: z_bf16 = (hi + hm).to(bf16) -> gelu_tanh in fp32 -> bf16
    z = (hi + hm[None, :]).to(Out_ptr.dtype.element_ty).to(tl.float32)
    # gelu_tanh(z) = 0.5 * z * (1 + tanh(sqrt(2/pi) * (z + 0.044715 * z^3)))
    k = 0.7978845608028654  # sqrt(2 / pi)
    inner = k * (z + 0.044715 * z * z * z)
    # tanh(u) via exp: (1 - exp(-2u))/(1 + exp(-2u)) or libdevice tanh
    t_val = tl.extra.cuda.libdevice.tanh(inner)
    y = 0.5 * z * (1.0 + t_val)
    tl.store(Out_ptr + base + offs_s[:, None] * C + offs_c[None, :], y.to(Out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _bcast_add_gelu_tanh_bwd_kernel(
    Himg_ptr, Hmouse_ptr, DY_ptr,
    Dimg_ptr, Dmouse_part_ptr,
    B_orig: tl.constexpr, B_eff: tl.constexpr, T: tl.constexpr, S: tl.constexpr, C: tl.constexpr,
    BLOCK_S: tl.constexpr, BLOCK_C: tl.constexpr,
):
    # Grid: (B_eff * T, cdiv(C, BLOCK_C)) -> each CTA loops over S, zero atomics!
    pid0 = tl.program_id(0)
    pid_c = tl.program_id(1)
    t = pid0 % T
    b_eff = pid0 // T
    b_orig = b_eff % B_orig

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    hm = tl.load(Hmouse_ptr + (b_orig * T + t) * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)

    base = (b_eff * T + t) * S * C
    k = 0.7978845608028654
    dm_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

    for s_start in range(0, S, BLOCK_S):
        offs_s = s_start + tl.arange(0, BLOCK_S)
        mask_s = offs_s < S
        mask = mask_s[:, None] & mask_c[None, :]
        ptrs = base + offs_s[:, None] * C + offs_c[None, :]
        hi = tl.load(Himg_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)

        z = (hi + hm[None, :]).to(Dimg_ptr.dtype.element_ty).to(tl.float32)
        z2 = z * z
        inner = k * (z + 0.044715 * z * z2)
        th = tl.extra.cuda.libdevice.tanh(inner)
        sech2 = 1.0 - th * th
        dgelu = 0.5 * (1.0 + th) + 0.5 * z * sech2 * k * (1.0 + 3.0 * 0.044715 * z2)
        dz = dy * dgelu
        dz_bf16 = dz.to(Dimg_ptr.dtype.element_ty)
        tl.store(Dimg_ptr + ptrs, dz_bf16, mask=mask)
        dm_acc += tl.sum(tl.where(mask, dz, 0.0), axis=0)

    tl.store(Dmouse_part_ptr + (b_eff * T + t) * C + offs_c, dm_acc, mask=mask_c)


class _BcastAddGeluTanhFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h_img, h_mouse):
        # h_img: [B_eff, T, S, C], h_mouse: [B_orig, T, C]
        h_img = h_img.contiguous()
        h_mouse = h_mouse.contiguous()
        B_eff, T, S, C = h_img.shape
        B_orig = h_mouse.shape[0]
        out = torch.empty_like(h_img)
        BLOCK_S, BLOCK_C = 32, 128
        grid = (B_eff * T * triton.cdiv(S, BLOCK_S), triton.cdiv(C, BLOCK_C))
        _bcast_add_gelu_tanh_fwd_kernel[grid](
            h_img, h_mouse, out,
            B_orig=B_orig, B_eff=B_eff, T=T, S=S, C=C,
            BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
        )
        ctx.save_for_backward(h_img, h_mouse)
        return out

    @staticmethod
    def backward(ctx, dy):
        h_img, h_mouse = ctx.saved_tensors
        dy = dy.contiguous()
        B_eff, T, S, C = h_img.shape
        B_orig = h_mouse.shape[0]
        d_img = torch.empty_like(h_img)
        d_mouse_part = torch.empty((B_eff, T, C), device=h_img.device, dtype=torch.float32)
        BLOCK_S, BLOCK_C = 32, 128
        grid = (B_eff * T, triton.cdiv(C, BLOCK_C))
        _bcast_add_gelu_tanh_bwd_kernel[grid](
            h_img, h_mouse, dy, d_img, d_mouse_part,
            B_orig=B_orig, B_eff=B_eff, T=T, S=S, C=C,
            BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
        )
        if B_eff == B_orig:
            d_mouse = d_mouse_part.to(h_mouse.dtype)
        else:
            d_mouse = d_mouse_part.view(B_eff // B_orig, B_orig, T, C).sum(dim=0).to(h_mouse.dtype)
        return d_img, d_mouse


# ---------------------------------------------------------------------------
# 2. Fused Triton Mouse Temporal QK-RMSNorm + RoPE + Block-Causal Attention
# ---------------------------------------------------------------------------
# qkv: [B_eff, T, S, 3, H, D] contiguous (T <= 32, D == 64, H == 16)
# out: [B_eff, T, S, H, D] contiguous
# Zero transposes, zero padding allocations, zero atomics (fixed-order reductions).

@triton.jit
def _apply_rope_64(x_fp32, cos_half, sin_half, T_PAD: tl.constexpr):
    # x_fp32: [T_PAD, 64] fp32; cos_half, sin_half: [T_PAD, 32] fp32
    x_pairs = tl.reshape(x_fp32, (T_PAD, 32, 2))
    x_even, x_odd = tl.split(x_pairs)
    y_even = x_even * cos_half - x_odd * sin_half
    y_odd = x_odd * cos_half + x_even * sin_half
    return tl.reshape(tl.join(y_even, y_odd), (T_PAD, 64))


@triton.jit
def _apply_rope_inv_64(dy_fp32, cos_half, sin_half, T_PAD: tl.constexpr):
    dy_pairs = tl.reshape(dy_fp32, (T_PAD, 32, 2))
    dy_even, dy_odd = tl.split(dy_pairs)
    dx_even = dy_even * cos_half + dy_odd * sin_half
    dx_odd = dy_odd * cos_half - dy_even * sin_half
    return tl.reshape(tl.join(dx_even, dx_odd), (T_PAD, 64))


@triton.jit
def _mouse_attn_fwd_kernel(
    QKV_ptr, Cos_ptr, Sin_ptr,
    Out_ptr, LSE_ptr,
    T: tl.constexpr, S: tl.constexpr, H: tl.constexpr,
    NFPB: tl.constexpr,
    EPS: tl.constexpr,
    T_PAD: tl.constexpr,
):
    # Grid: (B_eff * S, H)
    pid_bs = tl.program_id(0)
    h = tl.program_id(1)
    s = pid_bs % S
    b = pid_bs // S

    offs_t = tl.arange(0, T_PAD)
    mask_t = offs_t < T
    offs_d = tl.arange(0, 64)
    offs_half = tl.arange(0, 32)

    # Load cos/sin half [T_PAD, 32] (even indices since repeat_interleave(2))
    cos_h = tl.load(Cos_ptr + offs_t[:, None] * 64 + (offs_half[None, :] * 2), mask=mask_t[:, None], other=1.0).to(tl.float32)
    sin_h = tl.load(Sin_ptr + offs_t[:, None] * 64 + (offs_half[None, :] * 2), mask=mask_t[:, None], other=0.0).to(tl.float32)

    # Base offsets in QKV [B_eff, T, S, 3, H, 64]
    stride_b = T * S * 3 * H * 64
    stride_t = S * 3 * H * 64
    stride_s = 3 * H * 64
    stride_k = H * 64
    base_qkv = b * stride_b + offs_t[:, None] * stride_t + s * stride_s + h * 64 + offs_d[None, :]

    q_raw = tl.load(QKV_ptr + base_qkv + 0 * stride_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
    k_raw = tl.load(QKV_ptr + base_qkv + 1 * stride_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
    v_bf16 = tl.load(QKV_ptr + base_qkv + 2 * stride_k, mask=mask_t[:, None], other=0.0)

    # RMSNorm (no weight, matching action_module.py:WanRMSNorm)
    rstd_q = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1, keep_dims=True) * (1.0 / 64.0) + EPS)
    rstd_k = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1, keep_dims=True) * (1.0 / 64.0) + EPS)
    q_norm = (q_raw * rstd_q).to(Out_ptr.dtype.element_ty).to(tl.float32)
    k_norm = (k_raw * rstd_k).to(Out_ptr.dtype.element_ty).to(tl.float32)

    # RoPE -> bf16
    q_r = _apply_rope_64(q_norm, cos_h, sin_h, T_PAD).to(Out_ptr.dtype.element_ty)
    k_r = _apply_rope_64(k_norm, cos_h, sin_h, T_PAD).to(Out_ptr.dtype.element_ty)

    # Attention [T_PAD, T_PAD]
    qk = tl.dot(q_r, tl.trans(k_r)) * 0.125  # 1 / sqrt(64)
    q_blk = offs_t[:, None] // NFPB
    k_blk = offs_t[None, :] // NFPB
    valid = (offs_t[:, None] < T) & (offs_t[None, :] < T) & (k_blk <= q_blk)
    qk_masked = tl.where(valid, qk, -1e9)

    m = tl.max(qk_masked, axis=1)
    p = tl.where(valid, tl.exp(qk_masked - m[:, None]), 0.0)
    denom = tl.sum(p, axis=1)
    lse = m + tl.log(tl.where(mask_t, denom, 1.0))
    p = p / tl.where(mask_t, denom, 1.0)[:, None]

    o = tl.dot(p.to(Out_ptr.dtype.element_ty), v_bf16).to(Out_ptr.dtype.element_ty)

    # Store out [B_eff, T, S, H, 64] & lse [B_eff, S, H, T]
    out_ptrs = Out_ptr + ((b * T + offs_t[:, None]) * S + s) * (H * 64) + h * 64 + offs_d[None, :]
    tl.store(out_ptrs, o, mask=mask_t[:, None])
    lse_ptrs = LSE_ptr + ((b * S + s) * H + h) * T + offs_t
    tl.store(lse_ptrs, lse, mask=mask_t)


@triton.jit
def _mouse_attn_bwd_kernel(
    QKV_ptr, Cos_ptr, Sin_ptr, Out_ptr, LSE_ptr, DO_ptr,
    DQKV_ptr,
    T: tl.constexpr, S: tl.constexpr, H: tl.constexpr,
    NFPB: tl.constexpr,
    EPS: tl.constexpr,
    T_PAD: tl.constexpr,
):
    # Grid: (B_eff * S, H) — zero atomics, fixed-order reduction
    pid_bs = tl.program_id(0)
    h = tl.program_id(1)
    s = pid_bs % S
    b = pid_bs // S

    offs_t = tl.arange(0, T_PAD)
    mask_t = offs_t < T
    offs_d = tl.arange(0, 64)
    offs_half = tl.arange(0, 32)

    cos_h = tl.load(Cos_ptr + offs_t[:, None] * 64 + (offs_half[None, :] * 2), mask=mask_t[:, None], other=1.0).to(tl.float32)
    sin_h = tl.load(Sin_ptr + offs_t[:, None] * 64 + (offs_half[None, :] * 2), mask=mask_t[:, None], other=0.0).to(tl.float32)

    stride_b = T * S * 3 * H * 64
    stride_t = S * 3 * H * 64
    stride_s = 3 * H * 64
    stride_k = H * 64
    base_qkv = b * stride_b + offs_t[:, None] * stride_t + s * stride_s + h * 64 + offs_d[None, :]

    q_raw = tl.load(QKV_ptr + base_qkv + 0 * stride_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
    k_raw = tl.load(QKV_ptr + base_qkv + 1 * stride_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
    v_bf16 = tl.load(QKV_ptr + base_qkv + 2 * stride_k, mask=mask_t[:, None], other=0.0)

    out_off = ((b * T + offs_t[:, None]) * S + s) * (H * 64) + h * 64 + offs_d[None, :]
    o_bf16 = tl.load(Out_ptr + out_off, mask=mask_t[:, None], other=0.0)
    do_bf16 = tl.load(DO_ptr + out_off, mask=mask_t[:, None], other=0.0)
    lse = tl.load(LSE_ptr + ((b * S + s) * H + h) * T + offs_t, mask=mask_t, other=0.0)

    rstd_q = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1, keep_dims=True) * (1.0 / 64.0) + EPS)
    rstd_k = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1, keep_dims=True) * (1.0 / 64.0) + EPS)
    q_norm = (q_raw * rstd_q).to(Out_ptr.dtype.element_ty).to(tl.float32)
    k_norm = (k_raw * rstd_k).to(Out_ptr.dtype.element_ty).to(tl.float32)

    q_r = _apply_rope_64(q_norm, cos_h, sin_h, T_PAD).to(Out_ptr.dtype.element_ty)
    k_r = _apply_rope_64(k_norm, cos_h, sin_h, T_PAD).to(Out_ptr.dtype.element_ty)

    qk = tl.dot(q_r, tl.trans(k_r)) * 0.125
    q_blk = offs_t[:, None] // NFPB
    k_blk = offs_t[None, :] // NFPB
    valid = (offs_t[:, None] < T) & (offs_t[None, :] < T) & (k_blk <= q_blk)
    p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)

    # dV = P^T @ dO
    dv = tl.dot(tl.trans(p.to(Out_ptr.dtype.element_ty)), do_bf16)

    # dS = P * (dO @ V^T - rowsum(dO * O)) * scale
    dp = tl.dot(do_bf16, tl.trans(v_bf16))
    delta = tl.sum(do_bf16.to(tl.float32) * o_bf16.to(tl.float32), axis=1)
    ds = tl.where(valid, p * (dp - delta[:, None]) * 0.125, 0.0).to(Out_ptr.dtype.element_ty)

    dq_r = tl.dot(ds, k_r)
    dk_r = tl.dot(tl.trans(ds), q_r)

    # Inverse RoPE
    dq_n = _apply_rope_inv_64(dq_r, cos_h, sin_h, T_PAD)
    dk_n = _apply_rope_inv_64(dk_r, cos_h, sin_h, T_PAD)

    # RMSNorm backward
    dot_q = tl.sum(dq_n * q_raw, axis=1, keep_dims=True) * (1.0 / 64.0)
    dq_raw = rstd_q * (dq_n - q_raw * (rstd_q * rstd_q) * dot_q)

    dot_k = tl.sum(dk_n * k_raw, axis=1, keep_dims=True) * (1.0 / 64.0)
    dk_raw = rstd_k * (dk_n - k_raw * (rstd_k * rstd_k) * dot_k)

    tl.store(DQKV_ptr + base_qkv + 0 * stride_k, dq_raw.to(DQKV_ptr.dtype.element_ty), mask=mask_t[:, None])
    tl.store(DQKV_ptr + base_qkv + 1 * stride_k, dk_raw.to(DQKV_ptr.dtype.element_ty), mask=mask_t[:, None])
    tl.store(DQKV_ptr + base_qkv + 2 * stride_k, dv.to(DQKV_ptr.dtype.element_ty), mask=mask_t[:, None])


@triton.jit
def _mouse_attn_fwd_opt_kernel(
    QKV_ptr, Cos_ptr, Sin_ptr,
    Out_ptr, LSE_ptr,
    T: tl.constexpr, S: tl.constexpr, H: tl.constexpr,
    NFPB: tl.constexpr,
    EPS: tl.constexpr,
    T_PAD: tl.constexpr,
    GROUP_S: tl.constexpr,
):
    # Grid: (B_eff * cdiv(S, GROUP_S) * H,) with h inner for L2 locality
    pid = tl.program_id(0)
    h = pid % H
    rem = pid // H
    n_groups = tl.cdiv(S, GROUP_S)
    g = rem % n_groups
    b = rem // n_groups

    offs_t = tl.arange(0, T_PAD)
    mask_t = offs_t < T
    offs_d = tl.arange(0, 64)
    offs_half = tl.arange(0, 32)

    cos_h = tl.load(Cos_ptr + offs_t[:, None] * 64 + (offs_half[None, :] * 2), mask=mask_t[:, None], other=1.0).to(tl.float32)
    sin_h = tl.load(Sin_ptr + offs_t[:, None] * 64 + (offs_half[None, :] * 2), mask=mask_t[:, None], other=0.0).to(tl.float32)

    q_blk = offs_t[:, None] // NFPB
    k_blk = offs_t[None, :] // NFPB
    valid = (offs_t[:, None] < T) & (offs_t[None, :] < T) & (k_blk <= q_blk)

    stride_b = T * S * 3 * H * 64
    stride_t = S * 3 * H * 64
    stride_s = 3 * H * 64
    stride_k = H * 64

    s_start = g * GROUP_S
    for gi in range(GROUP_S):
        s = s_start + gi
        if s < S:
            base_qkv = b * stride_b + offs_t[:, None] * stride_t + s * stride_s + h * 64 + offs_d[None, :]
            q_raw = tl.load(QKV_ptr + base_qkv + 0 * stride_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
            k_raw = tl.load(QKV_ptr + base_qkv + 1 * stride_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
            v_bf16 = tl.load(QKV_ptr + base_qkv + 2 * stride_k, mask=mask_t[:, None], other=0.0)

            rstd_q = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1, keep_dims=True) * (1.0 / 64.0) + EPS)
            rstd_k = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1, keep_dims=True) * (1.0 / 64.0) + EPS)
            q_norm = (q_raw * rstd_q).to(Out_ptr.dtype.element_ty).to(tl.float32)
            k_norm = (k_raw * rstd_k).to(Out_ptr.dtype.element_ty).to(tl.float32)

            q_r = _apply_rope_64(q_norm, cos_h, sin_h, T_PAD).to(Out_ptr.dtype.element_ty)
            k_r = _apply_rope_64(k_norm, cos_h, sin_h, T_PAD).to(Out_ptr.dtype.element_ty)

            qk = tl.dot(q_r, tl.trans(k_r)) * 0.125
            qk_masked = tl.where(valid, qk, -1e9)

            m = tl.max(qk_masked, axis=1)
            p = tl.where(valid, tl.exp(qk_masked - m[:, None]), 0.0)
            denom = tl.sum(p, axis=1)
            lse = m + tl.log(tl.where(mask_t, denom, 1.0))
            p = p / tl.where(mask_t, denom, 1.0)[:, None]

            o = tl.dot(p.to(Out_ptr.dtype.element_ty), v_bf16).to(Out_ptr.dtype.element_ty)

            out_ptrs = Out_ptr + ((b * T + offs_t[:, None]) * S + s) * (H * 64) + h * 64 + offs_d[None, :]
            tl.store(out_ptrs, o, mask=mask_t[:, None])
            lse_ptrs = LSE_ptr + ((b * S + s) * H + h) * T + offs_t
            tl.store(lse_ptrs, lse, mask=mask_t)


@triton.jit
def _mouse_attn_bwd_opt_kernel(
    QKV_ptr, Cos_ptr, Sin_ptr, Out_ptr, LSE_ptr, DO_ptr,
    DQKV_ptr,
    T: tl.constexpr, S: tl.constexpr, H: tl.constexpr,
    NFPB: tl.constexpr,
    EPS: tl.constexpr,
    T_PAD: tl.constexpr,
    GROUP_S: tl.constexpr,
):
    pid = tl.program_id(0)
    h = pid % H
    rem = pid // H
    n_groups = tl.cdiv(S, GROUP_S)
    g = rem % n_groups
    b = rem // n_groups

    offs_t = tl.arange(0, T_PAD)
    mask_t = offs_t < T
    offs_d = tl.arange(0, 64)
    offs_half = tl.arange(0, 32)

    cos_h = tl.load(Cos_ptr + offs_t[:, None] * 64 + (offs_half[None, :] * 2), mask=mask_t[:, None], other=1.0).to(tl.float32)
    sin_h = tl.load(Sin_ptr + offs_t[:, None] * 64 + (offs_half[None, :] * 2), mask=mask_t[:, None], other=0.0).to(tl.float32)

    q_blk = offs_t[:, None] // NFPB
    k_blk = offs_t[None, :] // NFPB
    valid = (offs_t[:, None] < T) & (offs_t[None, :] < T) & (k_blk <= q_blk)

    stride_b = T * S * 3 * H * 64
    stride_t = S * 3 * H * 64
    stride_s = 3 * H * 64
    stride_k = H * 64

    s_start = g * GROUP_S
    for gi in range(GROUP_S):
        s = s_start + gi
        if s < S:
            base_qkv = b * stride_b + offs_t[:, None] * stride_t + s * stride_s + h * 64 + offs_d[None, :]
            q_raw = tl.load(QKV_ptr + base_qkv + 0 * stride_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
            k_raw = tl.load(QKV_ptr + base_qkv + 1 * stride_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
            v_bf16 = tl.load(QKV_ptr + base_qkv + 2 * stride_k, mask=mask_t[:, None], other=0.0)

            out_off = ((b * T + offs_t[:, None]) * S + s) * (H * 64) + h * 64 + offs_d[None, :]
            o_bf16 = tl.load(Out_ptr + out_off, mask=mask_t[:, None], other=0.0)
            do_bf16 = tl.load(DO_ptr + out_off, mask=mask_t[:, None], other=0.0)
            lse = tl.load(LSE_ptr + ((b * S + s) * H + h) * T + offs_t, mask=mask_t, other=0.0)

            rstd_q = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1, keep_dims=True) * (1.0 / 64.0) + EPS)
            rstd_k = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1, keep_dims=True) * (1.0 / 64.0) + EPS)
            q_norm = (q_raw * rstd_q).to(Out_ptr.dtype.element_ty).to(tl.float32)
            k_norm = (k_raw * rstd_k).to(Out_ptr.dtype.element_ty).to(tl.float32)

            q_r = _apply_rope_64(q_norm, cos_h, sin_h, T_PAD).to(Out_ptr.dtype.element_ty)
            k_r = _apply_rope_64(k_norm, cos_h, sin_h, T_PAD).to(Out_ptr.dtype.element_ty)

            qk = tl.dot(q_r, tl.trans(k_r)) * 0.125
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)

            dv = tl.dot(tl.trans(p.to(Out_ptr.dtype.element_ty)), do_bf16)
            dp = tl.dot(do_bf16, tl.trans(v_bf16))
            delta = tl.sum(do_bf16.to(tl.float32) * o_bf16.to(tl.float32), axis=1)
            ds = tl.where(valid, p * (dp - delta[:, None]) * 0.125, 0.0).to(Out_ptr.dtype.element_ty)

            dq_r = tl.dot(ds, k_r)
            dk_r = tl.dot(tl.trans(ds), q_r)

            dq_n = _apply_rope_inv_64(dq_r, cos_h, sin_h, T_PAD)
            dk_n = _apply_rope_inv_64(dk_r, cos_h, sin_h, T_PAD)

            dot_q = tl.sum(dq_n * q_raw, axis=1, keep_dims=True) * (1.0 / 64.0)
            dq_raw = rstd_q * (dq_n - q_raw * (rstd_q * rstd_q) * dot_q)

            dot_k = tl.sum(dk_n * k_raw, axis=1, keep_dims=True) * (1.0 / 64.0)
            dk_raw = rstd_k * (dk_n - k_raw * (rstd_k * rstd_k) * dot_k)

            tl.store(DQKV_ptr + base_qkv + 0 * stride_k, dq_raw.to(DQKV_ptr.dtype.element_ty), mask=mask_t[:, None])
            tl.store(DQKV_ptr + base_qkv + 1 * stride_k, dk_raw.to(DQKV_ptr.dtype.element_ty), mask=mask_t[:, None])
            tl.store(DQKV_ptr + base_qkv + 2 * stride_k, dv.to(DQKV_ptr.dtype.element_ty), mask=mask_t[:, None])


class _FusedMouseTemporalAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mouse_qkv, cos, sin, nfpb: int, eps: float):
        # mouse_qkv: [B_eff, T, S, 3, H, 64] contiguous
        mouse_qkv = mouse_qkv.contiguous()
        B_eff, T, S, three, H, D = mouse_qkv.shape
        assert three == 3 and D == 64 and T <= 32
        T_PAD = 32 if T > 16 else 16
        out = torch.empty((B_eff, T, S, H, D), device=mouse_qkv.device, dtype=mouse_qkv.dtype)
        lse = torch.empty((B_eff, S, H, T), device=mouse_qkv.device, dtype=torch.float32)
        if os.environ.get("FORGEWM_OPT_KERNEL_TUNING", "0") == "1":
            GROUP_S = 8
            grid = (B_eff * triton.cdiv(S, GROUP_S) * H,)
            _mouse_attn_fwd_opt_kernel[grid](
                mouse_qkv, cos, sin, out, lse,
                T=T, S=S, H=H, NFPB=nfpb, EPS=eps, T_PAD=T_PAD, GROUP_S=GROUP_S, num_warps=2,
            )
        else:
            grid = (B_eff * S, H)
            _mouse_attn_fwd_kernel[grid](
                mouse_qkv, cos, sin, out, lse,
                T=T, S=S, H=H, NFPB=nfpb, EPS=eps, T_PAD=T_PAD, num_warps=2,
            )
        ctx.save_for_backward(mouse_qkv, cos, sin, out, lse)
        ctx.nfpb = nfpb
        ctx.eps = eps
        ctx.T_PAD = T_PAD
        return out

    @staticmethod
    def backward(ctx, do):
        mouse_qkv, cos, sin, out, lse = ctx.saved_tensors
        do = do.contiguous()
        B_eff, T, S, _, H, D = mouse_qkv.shape
        dqkv = torch.empty_like(mouse_qkv)
        if os.environ.get("FORGEWM_OPT_KERNEL_TUNING", "0") == "1":
            GROUP_S = 8
            grid = (B_eff * triton.cdiv(S, GROUP_S) * H,)
            _mouse_attn_bwd_opt_kernel[grid](
                mouse_qkv, cos, sin, out, lse, do, dqkv,
                T=T, S=S, H=H, NFPB=ctx.nfpb, EPS=ctx.eps, T_PAD=ctx.T_PAD, GROUP_S=GROUP_S, num_warps=2,
            )
        else:
            grid = (B_eff * S, H)
            _mouse_attn_bwd_kernel[grid](
                mouse_qkv, cos, sin, out, lse, do, dqkv,
                T=T, S=S, H=H, NFPB=ctx.nfpb, EPS=ctx.eps, T_PAD=ctx.T_PAD, num_warps=2,
            )
        return dqkv, None, None, None, None


# ---------------------------------------------------------------------------
# 3. Fused Triton Keyboard Cross-Attention (Shared KV across S=880 & clean/noisy)
# ---------------------------------------------------------------------------
# q_raw:  [B_eff, T, S, H, 64] contiguous (applies Q RMSNorm + RoPE inside kernel!)
# k_rope: [B_orig, T, H, 64] contiguous (already RMSNorm'd + RoPE'd)
# v:      [B_orig, T, H, 64] contiguous
# out:    [B_eff, T, S, H, 64] contiguous
# Backward chunks S into N_CHUNKS=16 per (b_eff, h) — zero atomics, fixed-order reduction.

@triton.jit
def _kbd_attn_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, Cos_ptr, Sin_ptr,
    Out_ptr, LSE_ptr,
    B_orig: tl.constexpr, T: tl.constexpr, S: tl.constexpr, H: tl.constexpr,
    NFPB: tl.constexpr,
    EPS: tl.constexpr,
    T_PAD: tl.constexpr,
):
    # Grid: (B_eff * S, H)
    pid_bs = tl.program_id(0)
    h = tl.program_id(1)
    s = pid_bs % S
    b_eff = pid_bs // S
    b_orig = b_eff % B_orig

    offs_t = tl.arange(0, T_PAD)
    mask_t = offs_t < T
    offs_d = tl.arange(0, 64)
    offs_half = tl.arange(0, 32)

    cos_h = tl.load(Cos_ptr + offs_t[:, None] * 64 + (offs_half[None, :] * 2), mask=mask_t[:, None], other=1.0).to(tl.float32)
    sin_h = tl.load(Sin_ptr + offs_t[:, None] * 64 + (offs_half[None, :] * 2), mask=mask_t[:, None], other=0.0).to(tl.float32)

    q_off = ((b_eff * T + offs_t[:, None]) * S + s) * (H * 64) + h * 64 + offs_d[None, :]
    q_raw = tl.load(Q_ptr + q_off, mask=mask_t[:, None], other=0.0).to(tl.float32)

    kv_off = (b_orig * T + offs_t[:, None]) * (H * 64) + h * 64 + offs_d[None, :]
    k_r = tl.load(K_ptr + kv_off, mask=mask_t[:, None], other=0.0)
    v_bf16 = tl.load(V_ptr + kv_off, mask=mask_t[:, None], other=0.0)

    rstd_q = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1, keep_dims=True) * (1.0 / 64.0) + EPS)
    q_norm = (q_raw * rstd_q).to(Out_ptr.dtype.element_ty).to(tl.float32)
    q_r = _apply_rope_64(q_norm, cos_h, sin_h, T_PAD).to(Out_ptr.dtype.element_ty)

    qk = tl.dot(q_r, tl.trans(k_r)) * 0.125
    q_blk = offs_t[:, None] // NFPB
    k_blk = offs_t[None, :] // NFPB
    valid = (offs_t[:, None] < T) & (offs_t[None, :] < T) & (k_blk <= q_blk)
    qk_masked = tl.where(valid, qk, -1e9)

    m = tl.max(qk_masked, axis=1)
    p = tl.where(valid, tl.exp(qk_masked - m[:, None]), 0.0)
    denom = tl.sum(p, axis=1)
    lse = m + tl.log(tl.where(mask_t, denom, 1.0))
    p = p / tl.where(mask_t, denom, 1.0)[:, None]

    o = tl.dot(p.to(Out_ptr.dtype.element_ty), v_bf16).to(Out_ptr.dtype.element_ty)

    tl.store(Out_ptr + q_off, o, mask=mask_t[:, None])
    tl.store(LSE_ptr + ((b_eff * S + s) * H + h) * T + offs_t, lse, mask=mask_t)


@triton.jit
def _kbd_attn_bwd_kernel(
    Q_ptr, K_ptr, V_ptr, Cos_ptr, Sin_ptr, Out_ptr, LSE_ptr, DO_ptr,
    DQ_ptr, DK_part_ptr, DV_part_ptr,
    B_orig: tl.constexpr, T: tl.constexpr, S: tl.constexpr, H: tl.constexpr,
    N_CHUNKS: tl.constexpr, CHUNK_S: tl.constexpr,
    NFPB: tl.constexpr,
    EPS: tl.constexpr,
    T_PAD: tl.constexpr,
):
    # Grid: (B_eff * N_CHUNKS, H) — zero atomics, K/V kept in registers across CHUNK_S positions!
    pid_bc = tl.program_id(0)
    h = tl.program_id(1)
    c_idx = pid_bc % N_CHUNKS
    b_eff = pid_bc // N_CHUNKS
    b_orig = b_eff % B_orig

    offs_t = tl.arange(0, T_PAD)
    mask_t = offs_t < T
    offs_d = tl.arange(0, 64)
    offs_half = tl.arange(0, 32)

    cos_h = tl.load(Cos_ptr + offs_t[:, None] * 64 + (offs_half[None, :] * 2), mask=mask_t[:, None], other=1.0).to(tl.float32)
    sin_h = tl.load(Sin_ptr + offs_t[:, None] * 64 + (offs_half[None, :] * 2), mask=mask_t[:, None], other=0.0).to(tl.float32)

    kv_off = (b_orig * T + offs_t[:, None]) * (H * 64) + h * 64 + offs_d[None, :]
    k_r = tl.load(K_ptr + kv_off, mask=mask_t[:, None], other=0.0)
    v_bf16 = tl.load(V_ptr + kv_off, mask=mask_t[:, None], other=0.0)
    k_r_T = tl.trans(k_r)
    v_T = tl.trans(v_bf16)

    q_blk = offs_t[:, None] // NFPB
    k_blk = offs_t[None, :] // NFPB
    valid = (offs_t[:, None] < T) & (offs_t[None, :] < T) & (k_blk <= q_blk)

    dk_acc = tl.zeros((T_PAD, 64), dtype=tl.float32)
    dv_acc = tl.zeros((T_PAD, 64), dtype=tl.float32)

    s_start = c_idx * CHUNK_S
    s_end = tl.minimum(s_start + CHUNK_S, S)

    for s in range(s_start, s_end):
        q_off = ((b_eff * T + offs_t[:, None]) * S + s) * (H * 64) + h * 64 + offs_d[None, :]
        q_raw = tl.load(Q_ptr + q_off, mask=mask_t[:, None], other=0.0).to(tl.float32)
        o_bf16 = tl.load(Out_ptr + q_off, mask=mask_t[:, None], other=0.0)
        do_bf16 = tl.load(DO_ptr + q_off, mask=mask_t[:, None], other=0.0)
        lse = tl.load(LSE_ptr + ((b_eff * S + s) * H + h) * T + offs_t, mask=mask_t, other=0.0)

        rstd_q = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1, keep_dims=True) * (1.0 / 64.0) + EPS)
        q_norm = (q_raw * rstd_q).to(DQ_ptr.dtype.element_ty).to(tl.float32)
        q_r = _apply_rope_64(q_norm, cos_h, sin_h, T_PAD).to(DQ_ptr.dtype.element_ty)

        qk = tl.dot(q_r, k_r_T) * 0.125
        p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)

        dv_acc += tl.dot(tl.trans(p.to(DQ_ptr.dtype.element_ty)), do_bf16)
        dp = tl.dot(do_bf16, v_T)
        delta = tl.sum(do_bf16.to(tl.float32) * o_bf16.to(tl.float32), axis=1)
        ds = tl.where(valid, p * (dp - delta[:, None]) * 0.125, 0.0).to(DQ_ptr.dtype.element_ty)

        dk_acc += tl.dot(tl.trans(ds), q_r)
        dq_r = tl.dot(ds, k_r)
        dq_n = _apply_rope_inv_64(dq_r, cos_h, sin_h, T_PAD)
        dot_q = tl.sum(dq_n * q_raw, axis=1, keep_dims=True) * (1.0 / 64.0)
        dq_raw = rstd_q * (dq_n - q_raw * (rstd_q * rstd_q) * dot_q)
        tl.store(DQ_ptr + q_off, dq_raw.to(DQ_ptr.dtype.element_ty), mask=mask_t[:, None])

    part_off = ((b_eff * N_CHUNKS + c_idx) * T + offs_t[:, None]) * (H * 64) + h * 64 + offs_d[None, :]
    tl.store(DK_part_ptr + part_off, dk_acc, mask=mask_t[:, None])
    tl.store(DV_part_ptr + part_off, dv_acc, mask=mask_t[:, None])


@triton.jit
def _kbd_attn_fwd_bs3_kernel(
    Q_ptr, K_ptr, V_ptr, Cos_ptr, Sin_ptr, Out_ptr, LSE_ptr,
    B_orig: tl.constexpr, T: tl.constexpr, S: tl.constexpr, H: tl.constexpr,
    NFPB: tl.constexpr, EPS: tl.constexpr,
    GROUP_S: tl.constexpr,
):
    # Packs 3 spatial positions x T(<=21) frames into 64-row WGMMA-friendly tiles, sharing K/V in regs
    pid = tl.program_id(0)
    h = pid % H
    rem = pid // H
    n_groups = tl.cdiv(S, 3 * GROUP_S)
    g_idx = rem % n_groups
    b_eff = rem // n_groups
    b_orig = b_eff % B_orig

    offs_k = tl.arange(0, 32)
    mask_k = offs_k < T
    offs_d = tl.arange(0, 64)
    offs_half = tl.arange(0, 32)

    kv_off = (b_orig * T + offs_k[:, None]) * (H * 64) + h * 64 + offs_d[None, :]
    k_r = tl.load(K_ptr + kv_off, mask=mask_k[:, None], other=0.0)
    v_bf16 = tl.load(V_ptr + kv_off, mask=mask_k[:, None], other=0.0)
    k_r_T = tl.trans(k_r)

    offs_m = tl.arange(0, 64)
    m_valid = offs_m < (3 * T)
    m_s_loc = offs_m // T
    m_t = offs_m % T

    cos_h = tl.load(Cos_ptr + m_t[:, None] * 64 + (offs_half[None, :] * 2), mask=m_valid[:, None], other=1.0).to(tl.float32)
    sin_h = tl.load(Sin_ptr + m_t[:, None] * 64 + (offs_half[None, :] * 2), mask=m_valid[:, None], other=0.0).to(tl.float32)

    q_blk = m_t[:, None] // NFPB
    k_blk = offs_k[None, :] // NFPB
    base_valid = m_valid[:, None] & (offs_k[None, :] < T) & (k_blk <= q_blk)

    s_base_start = g_idx * (3 * GROUP_S)
    for gi in range(GROUP_S):
        s_base = s_base_start + gi * 3
        if s_base < S:
            s_idx = s_base + m_s_loc
            row_mask = m_valid & (s_idx < S)
            q_off = ((b_eff * T + m_t[:, None]) * S + s_idx[:, None]) * (H * 64) + h * 64 + offs_d[None, :]
            q_raw = tl.load(Q_ptr + q_off, mask=row_mask[:, None], other=0.0).to(tl.float32)
            rstd_q = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1, keep_dims=True) * (1.0 / 64.0) + EPS)
            q_norm = (q_raw * rstd_q).to(Out_ptr.dtype.element_ty).to(tl.float32)
            q_r = _apply_rope_64(q_norm, cos_h, sin_h, 64).to(Out_ptr.dtype.element_ty)

            qk = tl.dot(q_r, k_r_T) * 0.125
            valid = base_valid & (s_idx[:, None] < S)
            qk_m = tl.where(valid, qk, -1e9)
            mx = tl.max(qk_m, axis=1)
            p = tl.where(valid, tl.exp(qk_m - mx[:, None]), 0.0)
            denom = tl.sum(p, axis=1)
            lse_val = mx + tl.log(tl.where(row_mask, denom, 1.0))
            p = p / tl.where(row_mask, denom, 1.0)[:, None]
            o = tl.dot(p.to(Out_ptr.dtype.element_ty), v_bf16).to(Out_ptr.dtype.element_ty)

            tl.store(Out_ptr + q_off, o, mask=row_mask[:, None])
            lse_off = ((b_eff * S + s_idx) * H + h) * T + m_t
            tl.store(LSE_ptr + lse_off, lse_val, mask=row_mask)


@triton.jit
def _kbd_attn_bwd_bs3_kernel(
    Q_ptr, K_ptr, V_ptr, Cos_ptr, Sin_ptr, Out_ptr, LSE_ptr, DO_ptr,
    DQ_ptr, DK_part_ptr, DV_part_ptr,
    B_orig: tl.constexpr, T: tl.constexpr, S: tl.constexpr, H: tl.constexpr,
    N_CHUNKS: tl.constexpr, CHUNK_TILES: tl.constexpr,
    NFPB: tl.constexpr, EPS: tl.constexpr,
):
    pid = tl.program_id(0)
    h = pid % H
    rem = pid // H
    c_idx = rem % N_CHUNKS
    b_eff = rem // N_CHUNKS
    b_orig = b_eff % B_orig

    offs_k = tl.arange(0, 32)
    mask_k = offs_k < T
    offs_d = tl.arange(0, 64)
    offs_half = tl.arange(0, 32)

    kv_off = (b_orig * T + offs_k[:, None]) * (H * 64) + h * 64 + offs_d[None, :]
    k_r = tl.load(K_ptr + kv_off, mask=mask_k[:, None], other=0.0)
    v_bf16 = tl.load(V_ptr + kv_off, mask=mask_k[:, None], other=0.0)
    k_r_T = tl.trans(k_r)
    v_T = tl.trans(v_bf16)

    offs_m = tl.arange(0, 64)
    m_valid = offs_m < (3 * T)
    m_s_loc = offs_m // T
    m_t = offs_m % T

    cos_h = tl.load(Cos_ptr + m_t[:, None] * 64 + (offs_half[None, :] * 2), mask=m_valid[:, None], other=1.0).to(tl.float32)
    sin_h = tl.load(Sin_ptr + m_t[:, None] * 64 + (offs_half[None, :] * 2), mask=m_valid[:, None], other=0.0).to(tl.float32)

    q_blk = m_t[:, None] // NFPB
    k_blk = offs_k[None, :] // NFPB
    base_valid = m_valid[:, None] & (offs_k[None, :] < T) & (k_blk <= q_blk)

    dk_acc = tl.zeros((32, 64), dtype=tl.float32)
    dv_acc = tl.zeros((32, 64), dtype=tl.float32)

    s_start = c_idx * CHUNK_TILES * 3
    for ti in range(CHUNK_TILES):
        s_base = s_start + ti * 3
        if s_base < S:
            s_idx = s_base + m_s_loc
            row_mask = m_valid & (s_idx < S)
            q_off = ((b_eff * T + m_t[:, None]) * S + s_idx[:, None]) * (H * 64) + h * 64 + offs_d[None, :]
            q_raw = tl.load(Q_ptr + q_off, mask=row_mask[:, None], other=0.0).to(tl.float32)
            o_bf16 = tl.load(Out_ptr + q_off, mask=row_mask[:, None], other=0.0)
            do_bf16 = tl.load(DO_ptr + q_off, mask=row_mask[:, None], other=0.0)
            lse_v = tl.load(LSE_ptr + ((b_eff * S + s_idx) * H + h) * T + m_t, mask=row_mask, other=0.0)

            rstd_q = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1, keep_dims=True) * (1.0 / 64.0) + EPS)
            q_norm = (q_raw * rstd_q).to(DQ_ptr.dtype.element_ty).to(tl.float32)
            q_r = _apply_rope_64(q_norm, cos_h, sin_h, 64).to(DQ_ptr.dtype.element_ty)

            qk = tl.dot(q_r, k_r_T) * 0.125
            valid = base_valid & (s_idx[:, None] < S)
            p = tl.where(valid, tl.exp(qk - lse_v[:, None]), 0.0)
            dv_acc += tl.dot(tl.trans(p.to(DQ_ptr.dtype.element_ty)), do_bf16)

            dp = tl.dot(do_bf16, v_T)
            delta = tl.sum(do_bf16.to(tl.float32) * o_bf16.to(tl.float32), axis=1)
            ds = tl.where(valid, p * (dp - delta[:, None]) * 0.125, 0.0).to(DQ_ptr.dtype.element_ty)

            dk_acc += tl.dot(tl.trans(ds), q_r)
            dq_r = tl.dot(ds, k_r)
            dq_n = _apply_rope_inv_64(dq_r, cos_h, sin_h, 64)
            dot_q = tl.sum(dq_n * q_raw, axis=1, keep_dims=True) * (1.0 / 64.0)
            dq_raw = rstd_q * (dq_n - q_raw * (rstd_q * rstd_q) * dot_q)
            tl.store(DQ_ptr + q_off, dq_raw.to(DQ_ptr.dtype.element_ty), mask=row_mask[:, None])

    part_off = ((b_eff * N_CHUNKS + c_idx) * T + offs_k[:, None]) * (H * 64) + h * 64 + offs_d[None, :]
    tl.store(DK_part_ptr + part_off, dk_acc, mask=mask_k[:, None])
    tl.store(DV_part_ptr + part_off, dv_acc, mask=mask_k[:, None])


class _FusedKbdTemporalAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_raw, k_rope, v, cos, sin, nfpb: int, eps: float):
        q_raw = q_raw.contiguous()
        k_rope = k_rope.contiguous()
        v = v.contiguous()
        B_eff, T, S, H, D = q_raw.shape
        B_orig = k_rope.shape[0]
        assert D == 64 and T <= 32
        T_PAD = 32 if T > 16 else 16
        out = torch.empty_like(q_raw)
        lse = torch.empty((B_eff, S, H, T), device=q_raw.device, dtype=torch.float32)
        if os.environ.get("FORGEWM_OPT_KERNEL_TUNING", "0") == "1" and T <= 21:
            GROUP_S = 8
            grid = (B_eff * triton.cdiv(S, 3 * GROUP_S) * H,)
            _kbd_attn_fwd_bs3_kernel[grid](
                q_raw, k_rope, v, cos, sin, out, lse,
                B_orig=B_orig, T=T, S=S, H=H, NFPB=nfpb, EPS=eps, GROUP_S=GROUP_S, num_warps=2,
            )
        else:
            grid = (B_eff * S, H)
            _kbd_attn_fwd_kernel[grid](
                q_raw, k_rope, v, cos, sin, out, lse,
                B_orig=B_orig, T=T, S=S, H=H, NFPB=nfpb, EPS=eps, T_PAD=T_PAD, num_warps=2,
            )
        ctx.save_for_backward(q_raw, k_rope, v, cos, sin, out, lse)
        ctx.nfpb = nfpb
        ctx.eps = eps
        ctx.T_PAD = T_PAD
        return out

    @staticmethod
    def backward(ctx, do):
        q_raw, k_rope, v, cos, sin, out, lse = ctx.saved_tensors
        do = do.contiguous()
        B_eff, T, S, H, D = q_raw.shape
        B_orig = k_rope.shape[0]
        dq = torch.empty_like(q_raw)
        if os.environ.get("FORGEWM_OPT_KERNEL_TUNING", "0") == "1" and T <= 21:
            CHUNK_TILES = 8
            N_CHUNKS = triton.cdiv(triton.cdiv(S, 3), CHUNK_TILES)
            dk_part = torch.empty((B_eff, N_CHUNKS, T, H, D), device=q_raw.device, dtype=torch.float32)
            dv_part = torch.empty((B_eff, N_CHUNKS, T, H, D), device=q_raw.device, dtype=torch.float32)
            grid = (B_eff * N_CHUNKS * H,)
            _kbd_attn_bwd_bs3_kernel[grid](
                q_raw, k_rope, v, cos, sin, out, lse, do,
                dq, dk_part, dv_part,
                B_orig=B_orig, T=T, S=S, H=H,
                N_CHUNKS=N_CHUNKS, CHUNK_TILES=CHUNK_TILES,
                NFPB=ctx.nfpb, EPS=ctx.eps, num_warps=4,
            )
        else:
            N_CHUNKS = 16
            CHUNK_S = (S + N_CHUNKS - 1) // N_CHUNKS
            dk_part = torch.empty((B_eff, N_CHUNKS, T, H, D), device=q_raw.device, dtype=torch.float32)
            dv_part = torch.empty((B_eff, N_CHUNKS, T, H, D), device=q_raw.device, dtype=torch.float32)
            grid = (B_eff * N_CHUNKS, H)
            _kbd_attn_bwd_kernel[grid](
                q_raw, k_rope, v, cos, sin, out, lse, do,
                dq, dk_part, dv_part,
                B_orig=B_orig, T=T, S=S, H=H,
                N_CHUNKS=N_CHUNKS, CHUNK_S=CHUNK_S,
                NFPB=ctx.nfpb, EPS=ctx.eps, T_PAD=ctx.T_PAD, num_warps=2,
            )
        # Deterministic sum over chunks and clean/noisy replications
        reps = B_eff // B_orig
        dk = dk_part.view(reps, B_orig, N_CHUNKS, T, H, D).sum(dim=(0, 2)).to(k_rope.dtype)
        dv = dv_part.view(reps, B_orig, N_CHUNKS, T, H, D).sum(dim=(0, 2)).to(v.dtype)
        return dq, dk, dv, None, None, None, None


# ---------------------------------------------------------------------------
# 4. Batched ActionModule forward entry point (supports clean+noisy fused!)
# ---------------------------------------------------------------------------

def _get_cached_rope_slice(action_mod, T: int, device: torch.device):
    cache = getattr(action_mod, "_opt_rope_cache", None)
    if cache is None:
        cache = {}
        action_mod._opt_rope_cache = cache
    key = (T, device)
    pair = cache.get(key)
    if pair is None:
        cos = action_mod.freqs_cos[:T].to(device=device, dtype=torch.float32).contiguous()
        sin = action_mod.freqs_sin[:T].to(device=device, dtype=torch.float32).contiguous()
        pair = (cos, sin)
        cache[key] = pair
    return pair


def action_module_forward_opt(
    action_mod,
    x: torch.Tensor,  # [B_eff, T*S, C] (B_eff == B or 2*B when clean+noisy batched)
    tt: int,
    th: int,
    tw: int,
    mouse_condition: torch.Tensor,
    keyboard_condition: torch.Tensor,
    num_frame_per_block: int = 3,
) -> torch.Tensor:
    B_eff, TS, C_img = x.shape
    T = int(tt)
    S = int(th) * int(tw)
    assert TS == T * S
    B_orig = keyboard_condition.shape[0]
    assert B_eff % B_orig == 0
    pad_t = action_mod.vae_time_compression_ratio * action_mod.windows_size
    vae_tcr = action_mod.vae_time_compression_ratio
    H = action_mod.heads_num
    D = 64  # mouse_hidden_dim // heads_num == 1024 // 16 == 64

    cos, sin = _get_cached_rope_slice(action_mod, T, x.device)
    hidden_states = x

    # --- Mouse branch ---
    if action_mod.enable_mouse and mouse_condition is not None:
        C_m = mouse_condition.shape[-1]
        pad = mouse_condition[:, 0:1, :].expand(-1, pad_t, -1)
        mc_pad = torch.cat([pad, mouse_condition], dim=1)  # [B_orig, N_frames + pad_t, C_m]
        # Equivalent to [mc_pad[:, 4*i : 4*i + pad_t, :] for i in range(T)]
        group_mouse_base = (
            mc_pad[:, :-1]
            .unfold(1, pad_t, vae_tcr)
            .transpose(2, 3)
            .reshape(B_orig, T, pad_t * C_m)
        )

        # Exact algebraic split of mouse_mlp[0]: Linear(1536 + 24 -> 1024) + GELU(tanh)
        lin0 = action_mod.mouse_mlp[0]
        w0 = lin0.weight
        b0 = lin0.bias
        h_img = F.linear(hidden_states, w0[:, :C_img].contiguous(), b0).view(B_eff, T, S, -1)
        h_mouse = F.linear(group_mouse_base, w0[:, C_img:].contiguous(), None)  # [B_orig, T, 1024]
        h_gelu = _BcastAddGeluTanhFn.apply(h_img, h_mouse)
        # mouse_mlp[2]: Linear(1024 -> 1024), mouse_mlp[3]: LayerNorm(1024)
        h_lin2 = action_mod.mouse_mlp[2](h_gelu)
        if os.environ.get("FORGEWM_OPT_KERNEL_TUNING", "0") == "1" and h_lin2.is_cuda:
            from wan.modules.dit_fused import fused_layernorm_affine
            ln_m = action_mod.mouse_mlp[3]
            h_mlp = fused_layernorm_affine(h_lin2, ln_m.weight, ln_m.bias, ln_m.eps)
        else:
            h_mlp = action_mod.mouse_mlp[3](h_lin2)
        mouse_qkv = action_mod.t_qkv(h_mlp).view(B_eff, T, S, 3, H, D)

        attn_m = _FusedMouseTemporalAttnFn.apply(
            mouse_qkv, cos, sin, num_frame_per_block, action_mod.img_attn_q_norm.eps,
        ).view(B_eff, TS, H * D)
        hidden_states = hidden_states + action_mod.proj_mouse(attn_m)

    # --- Keyboard branch ---
    if action_mod.enable_keyboard and keyboard_condition is not None:
        pad = keyboard_condition[:, 0:1, :].expand(-1, pad_t, -1)
        kc_pad = torch.cat([pad, keyboard_condition], dim=1)  # [B_orig, 93, 6]
        kc_emb = action_mod.keyboard_embed(kc_pad)  # [B_orig, 93, 128]
        group_kbd = (
            kc_emb[:, :-1]
            .unfold(1, pad_t, vae_tcr)
            .transpose(2, 3)
            .reshape(B_orig, T, -1)
        )

        mouse_q = action_mod.mouse_attn_q(hidden_states).view(B_eff, T, S, H, D)
        kbd_kv = action_mod.keyboard_attn_kv(group_kbd).view(B_orig, T, 2, H, D)
        k_raw = kbd_kv[:, :, 0]
        v_kbd = kbd_kv[:, :, 1]

        # RMSNorm + RoPE on tiny k_raw [B_orig, T, H, D]
        k_norm = action_mod.key_attn_k_norm(k_raw).to(v_kbd.dtype)
        # Apply RoPE matching posemb_layers.apply_rotary_emb
        k_f = k_norm.float()
        k_real, k_imag = k_f.reshape(B_orig, T, H, D // 2, 2).unbind(-1)
        k_rot = torch.stack([-k_imag, k_real], dim=-1).flatten(3)
        c_b = cos.view(1, T, 1, D)
        s_b = sin.view(1, T, 1, D)
        k_rope = (k_f * c_b + k_rot * s_b).to(v_kbd.dtype)

        attn_k = _FusedKbdTemporalAttnFn.apply(
            mouse_q, k_rope, v_kbd, cos, sin, num_frame_per_block, action_mod.key_attn_q_norm.eps,
        ).view(B_eff, TS, H * D)
        hidden_states = hidden_states + action_mod.proj_keyboard(attn_k)

    return hidden_states

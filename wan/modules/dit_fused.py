"""Fused deterministic Triton kernels for DiT blocks (CausalWanAttentionBlock).

Eliminates:
  - FP64 complex RoPE (4x rope_apply/block + 3D freqs_i rebuild + chunk/cat copies + ~1.0 GiB/block saved fp64 buffers)
  - Separate WanRMSNorm fp32 casts & intermediates for self_attn (fused with 3D TF RoPE!) and cross_attn
  - Separate WanLayerNorm + unflatten + scale/shift + flatten (fused AdaLN)
  - Separate unflatten + gate mul + residual add (fused GatedResidual, zero-copy dx=do)

All backward reductions use fixed-chunk parallel reductions (zero atomics; note that full end-to-end training runs may still vary slightly across deterministic reruns).
"""
import os
import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Cached 3D RoPE cos/sin table [F*H*W, head_dim // 2] in fp32
# ---------------------------------------------------------------------------

_ROPE_3D_CACHE = {}


def get_3d_rope_cos_sin(freqs: torch.Tensor, f: int, h: int, w: int, head_dim: int):
    c = head_dim // 2
    key = (freqs.data_ptr(), f, h, w, c, freqs.device)
    cached = _ROPE_3D_CACHE.get(key)
    if cached is not None:
        return cached
    f_splits = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    freqs_i = torch.cat([
        f_splits[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        f_splits[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        f_splits[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(f * h * w, c)
    cos_3d = freqs_i.real.to(torch.float32).contiguous()
    sin_3d = freqs_i.imag.to(torch.float32).contiguous()
    _ROPE_3D_CACHE[key] = (cos_3d, sin_3d)
    return cos_3d, sin_3d


# ---------------------------------------------------------------------------
# 1. Fused WanRMSNorm(dim=1536) + Teacher-Forcing 3D RoPE (head_dim=128)
# ---------------------------------------------------------------------------

@triton.jit
def _rmsnorm_tf_rope_fwd_kernel(
    X_ptr, W_ptr, Cos_ptr, Sin_ptr,
    Out_ptr, Rstd_ptr,
    S_half: tl.constexpr,
    C: tl.constexpr,
    HALF_C: tl.constexpr,
    HALF_D: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    row = tl.program_id(0)
    pos = row % S_half

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    x_f = tl.load(X_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    w_f = tl.load(W_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)

    rstd = tl.rsqrt(tl.sum(x_f * x_f) * (1.0 / C) + EPS)
    tl.store(Rstd_ptr + row, rstd)

    y_f = (x_f * rstd).to(Out_ptr.dtype.element_ty).to(tl.float32) * w_f

    # Split interleaved (even, odd) pairs
    y_even, y_odd = tl.split(tl.reshape(y_f, (BLOCK_HALF, 2)))
    offs_p = tl.arange(0, BLOCK_HALF)
    mask_p = offs_p < HALF_C
    freq_idx = offs_p % HALF_D
    c_val = tl.load(Cos_ptr + pos * HALF_D + freq_idx, mask=mask_p, other=1.0)
    s_val = tl.load(Sin_ptr + pos * HALF_D + freq_idx, mask=mask_p, other=0.0)

    o_even = y_even * c_val - y_odd * s_val
    o_odd = y_odd * c_val + y_even * s_val
    o_f = tl.reshape(tl.join(o_even, o_odd), (BLOCK_C,))
    tl.store(Out_ptr + row * C + offs_c, o_f.to(Out_ptr.dtype.element_ty), mask=mask_c)


@triton.jit
def _rmsnorm_tf_rope_bwd_kernel(
    X_ptr, W_ptr, Cos_ptr, Sin_ptr, Rstd_ptr, DO_ptr,
    DX_ptr, DW_part_ptr,
    N_ROWS,
    S_half: tl.constexpr,
    C: tl.constexpr,
    HALF_C: tl.constexpr,
    HALF_D: tl.constexpr,
    N_CHUNKS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    cid = tl.program_id(0)
    rows_per_chunk = tl.cdiv(N_ROWS, N_CHUNKS)
    r_start = cid * rows_per_chunk
    r_end = tl.minimum(r_start + rows_per_chunk, N_ROWS)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    offs_p = tl.arange(0, BLOCK_HALF)
    mask_p = offs_p < HALF_C
    freq_idx = offs_p % HALF_D

    w_f = tl.load(W_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

    for row in range(r_start, r_end):
        pos = row % S_half
        x_f = tl.load(X_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        do_f = tl.load(DO_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        rstd = tl.load(Rstd_ptr + row)

        # Inverse RoPE on do_f
        do_even, do_odd = tl.split(tl.reshape(do_f, (BLOCK_HALF, 2)))
        c_val = tl.load(Cos_ptr + pos * HALF_D + freq_idx, mask=mask_p, other=1.0)
        s_val = tl.load(Sin_ptr + pos * HALF_D + freq_idx, mask=mask_p, other=0.0)
        dy_even = do_even * c_val + do_odd * s_val
        dy_odd = do_odd * c_val - do_even * s_val
        dy_f = tl.reshape(tl.join(dy_even, dy_odd), (BLOCK_C,))

        x_norm_b = (x_f * rstd).to(DX_ptr.dtype.element_ty).to(tl.float32)
        dw_acc += dy_f * x_norm_b

        dy_w = dy_f * w_f
        dot = tl.sum(tl.where(mask_c, dy_w * x_f, 0.0)) * (1.0 / C)
        dx_f = rstd * (dy_w - x_f * (rstd * rstd) * dot)
        tl.store(DX_ptr + row * C + offs_c, dx_f.to(DX_ptr.dtype.element_ty), mask=mask_c)

    tl.store(DW_part_ptr + cid * C + offs_c, dw_acc, mask=mask_c)


class _FusedRMSNormTFRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, cos_3d, sin_3d, num_heads: int, eps: float):
        # x: [B, S, C] where S == S_half or 2*S_half; cos_3d/sin_3d: [S_half, head_dim//2]
        x = x.contiguous()
        weight = weight.contiguous()
        B, S, C = x.shape
        head_dim = C // num_heads
        S_half = cos_3d.shape[0]
        assert S % S_half == 0 and head_dim % 2 == 0
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_HALF = BLOCK_C // 2
        N_ROWS = B * S

        out = torch.empty_like(x)
        rstd = torch.empty((N_ROWS,), device=x.device, dtype=torch.float32)
        _rmsnorm_tf_rope_fwd_kernel[(N_ROWS,)](
            x, weight, cos_3d, sin_3d, out, rstd,
            S_half=S_half, C=C, HALF_C=C // 2, HALF_D=head_dim // 2,
            EPS=eps, BLOCK_C=BLOCK_C, BLOCK_HALF=BLOCK_HALF, num_warps=4,
        )
        ctx.save_for_backward(x, weight, cos_3d, sin_3d, rstd)
        ctx.num_heads = num_heads
        ctx.BLOCK_C = BLOCK_C
        return out.view(B, S, num_heads, head_dim)

    @staticmethod
    def backward(ctx, do):
        x, weight, cos_3d, sin_3d, rstd = ctx.saved_tensors
        B, S, C = x.shape
        head_dim = C // ctx.num_heads
        S_half = cos_3d.shape[0]
        N_ROWS = B * S
        do_flat = do.contiguous().view(B, S, C)

        N_CHUNKS = min(156, N_ROWS)
        dx = torch.empty_like(x)
        dw_part = torch.empty((N_CHUNKS, C), device=x.device, dtype=torch.float32)
        _rmsnorm_tf_rope_bwd_kernel[(N_CHUNKS,)](
            x, weight, cos_3d, sin_3d, rstd, do_flat,
            dx, dw_part,
            N_ROWS=N_ROWS, S_half=S_half, C=C, HALF_C=C // 2, HALF_D=head_dim // 2,
            N_CHUNKS=N_CHUNKS, BLOCK_C=ctx.BLOCK_C, BLOCK_HALF=ctx.BLOCK_C // 2, num_warps=4,
        )
        dw = dw_part.sum(dim=0).to(weight.dtype)
        return dx, dw, None, None, None, None


def fused_rmsnorm_tf_rope(x, weight, freqs, grid_sizes, num_heads: int, eps: float = 1e-6):
    gs = grid_sizes.tolist() if grid_sizes.ndim == 1 else grid_sizes[0].tolist()
    f, h, w = int(gs[0]), int(gs[1]), int(gs[2])
    head_dim = x.shape[-1] // num_heads
    cos_3d, sin_3d = get_3d_rope_cos_sin(freqs, f, h, w, head_dim)
    return _FusedRMSNormTFRoPEFn.apply(x, weight, cos_3d, sin_3d, num_heads, eps)


# ---------------------------------------------------------------------------
# 2. Fused WanRMSNorm(dim=1536) without RoPE (for WanI2VCrossAttention)
# ---------------------------------------------------------------------------

@triton.jit
def _rmsnorm_fwd_kernel(
    X_ptr, W_ptr, Out_ptr, Rstd_ptr,
    C: tl.constexpr, EPS: tl.constexpr, BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    x_f = tl.load(X_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    w_f = tl.load(W_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x_f * x_f) * (1.0 / C) + EPS)
    tl.store(Rstd_ptr + row, rstd)
    y_f = (x_f * rstd).to(Out_ptr.dtype.element_ty).to(tl.float32) * w_f
    tl.store(Out_ptr + row * C + offs_c, y_f.to(Out_ptr.dtype.element_ty), mask=mask_c)


@triton.jit
def _rmsnorm_bwd_kernel(
    X_ptr, W_ptr, Rstd_ptr, DO_ptr, DX_ptr, DW_part_ptr,
    N_ROWS,
    C: tl.constexpr, N_CHUNKS: tl.constexpr, BLOCK_C: tl.constexpr,
):
    cid = tl.program_id(0)
    rows_per_chunk = tl.cdiv(N_ROWS, N_CHUNKS)
    r_start = cid * rows_per_chunk
    r_end = tl.minimum(r_start + rows_per_chunk, N_ROWS)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    w_f = tl.load(W_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

    for row in range(r_start, r_end):
        x_f = tl.load(X_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        dy_f = tl.load(DO_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        rstd = tl.load(Rstd_ptr + row)
        x_norm_b = (x_f * rstd).to(DX_ptr.dtype.element_ty).to(tl.float32)
        dw_acc += dy_f * x_norm_b
        dy_w = dy_f * w_f
        dot = tl.sum(tl.where(mask_c, dy_w * x_f, 0.0)) * (1.0 / C)
        dx_f = rstd * (dy_w - x_f * (rstd * rstd) * dot)
        tl.store(DX_ptr + row * C + offs_c, dx_f.to(DX_ptr.dtype.element_ty), mask=mask_c)

    tl.store(DW_part_ptr + cid * C + offs_c, dw_acc, mask=mask_c)


class _FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps: float):
        x = x.contiguous()
        weight = weight.contiguous()
        orig_shape = x.shape
        C = orig_shape[-1]
        N_ROWS = x.numel() // C
        BLOCK_C = triton.next_power_of_2(C)
        out = torch.empty_like(x)
        rstd = torch.empty((N_ROWS,), device=x.device, dtype=torch.float32)
        _rmsnorm_fwd_kernel[(N_ROWS,)](
            x, weight, out, rstd, C=C, EPS=eps, BLOCK_C=BLOCK_C, num_warps=4,
        )
        ctx.save_for_backward(x, weight, rstd)
        ctx.BLOCK_C = BLOCK_C
        return out

    @staticmethod
    def backward(ctx, do):
        x, weight, rstd = ctx.saved_tensors
        do = do.contiguous()
        C = x.shape[-1]
        N_ROWS = x.numel() // C
        N_CHUNKS = min(156, N_ROWS)
        dx = torch.empty_like(x)
        dw_part = torch.empty((N_CHUNKS, C), device=x.device, dtype=torch.float32)
        _rmsnorm_bwd_kernel[(N_CHUNKS,)](
            x, weight, rstd, do, dx, dw_part,
            N_ROWS=N_ROWS, C=C, N_CHUNKS=N_CHUNKS, BLOCK_C=ctx.BLOCK_C, num_warps=4,
        )
        dw = dw_part.sum(dim=0).to(weight.dtype)
        return dx, dw, None


def fused_rmsnorm(x, weight, eps: float = 1e-6):
    return _FusedRMSNormFn.apply(x, weight, eps)


# ---------------------------------------------------------------------------
# 3. Fused AdaLN: (WanLayerNorm(x).unflatten(1, (F, S_f)) * (1 + scale) + shift).flatten(1, 2)
# ---------------------------------------------------------------------------

@triton.jit
def _adaln_fwd_kernel(
    X_ptr, Scale_ptr, Shift_ptr,
    Out_ptr, Mean_ptr, Rstd_ptr,
    S_f: tl.constexpr, C: tl.constexpr, EPS: tl.constexpr, BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    bf_idx = row // S_f
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    x_f = tl.load(X_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    mean = tl.sum(x_f) * (1.0 / C)
    diff = tl.where(mask_c, x_f - mean, 0.0)
    var = tl.sum(diff * diff) * (1.0 / C)
    rstd = tl.rsqrt(var + EPS)
    tl.store(Mean_ptr + row, mean)
    tl.store(Rstd_ptr + row, rstd)

    x_norm = (diff * rstd).to(Out_ptr.dtype.element_ty).to(tl.float32)
    sc = tl.load(Scale_ptr + bf_idx * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    sh = tl.load(Shift_ptr + bf_idx * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    # Match (1 + scale) bf16 rounding
    one_p_sc = (1.0 + sc).to(Out_ptr.dtype.element_ty).to(tl.float32)
    out = x_norm * one_p_sc + sh
    tl.store(Out_ptr + row * C + offs_c, out.to(Out_ptr.dtype.element_ty), mask=mask_c)


@triton.jit
def _adaln_bwd_kernel(
    X_ptr, Scale_ptr, Mean_ptr, Rstd_ptr, DO_ptr,
    DX_ptr, DScale_part_ptr, DShift_part_ptr,
    S_f: tl.constexpr, C: tl.constexpr,
    N_SUB: tl.constexpr, BLOCK_C: tl.constexpr,
):
    # Grid: (B * F, N_SUB) — zero atomics, fixed-order reduction
    bf_idx = tl.program_id(0)
    sub = tl.program_id(1)
    s_per_sub = tl.cdiv(S_f, N_SUB)
    s_start = sub * s_per_sub
    s_end = tl.minimum(s_start + s_per_sub, S_f)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    sc = tl.load(Scale_ptr + bf_idx * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    one_p_sc = (1.0 + sc).to(DX_ptr.dtype.element_ty).to(tl.float32)

    dsc_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    dsh_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

    base_row = bf_idx * S_f
    for s in range(s_start, s_end):
        row = base_row + s
        x_f = tl.load(X_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        do_f = tl.load(DO_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        mean = tl.load(Mean_ptr + row)
        rstd = tl.load(Rstd_ptr + row)

        diff = tl.where(mask_c, x_f - mean, 0.0)
        x_norm_f = diff * rstd
        x_norm_b = x_norm_f.to(DX_ptr.dtype.element_ty).to(tl.float32)

        dsh_acc += do_f
        dsc_acc += do_f * x_norm_b

        dy = do_f * one_p_sc
        c1 = tl.sum(tl.where(mask_c, dy, 0.0)) * (1.0 / C)
        c2 = tl.sum(tl.where(mask_c, dy * x_norm_f, 0.0)) * (1.0 / C)
        dx = rstd * (dy - c1 - x_norm_f * c2)
        tl.store(DX_ptr + row * C + offs_c, dx.to(DX_ptr.dtype.element_ty), mask=mask_c)

    part_off = (bf_idx * N_SUB + sub) * C + offs_c
    tl.store(DScale_part_ptr + part_off, dsc_acc, mask=mask_c)
    tl.store(DShift_part_ptr + part_off, dsh_acc, mask=mask_c)


class _FusedAdaLNFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, shift, num_frames: int, frame_seqlen: int, eps: float):
        # x: [B, F*S_f, C]; scale, shift: [B, F, 1, C]
        x = x.contiguous()
        sc_c = scale.contiguous()
        sh_c = shift.contiguous()
        B, L, C = x.shape
        assert L == num_frames * frame_seqlen
        BLOCK_C = triton.next_power_of_2(C)
        N_ROWS = B * L

        out = torch.empty_like(x)
        mean = torch.empty((N_ROWS,), device=x.device, dtype=torch.float32)
        rstd = torch.empty((N_ROWS,), device=x.device, dtype=torch.float32)
        _adaln_fwd_kernel[(N_ROWS,)](
            x, sc_c, sh_c, out, mean, rstd,
            S_f=frame_seqlen, C=C, EPS=eps, BLOCK_C=BLOCK_C, num_warps=4,
        )
        ctx.save_for_backward(x, sc_c, mean, rstd)
        ctx.num_frames = num_frames
        ctx.frame_seqlen = frame_seqlen
        ctx.BLOCK_C = BLOCK_C
        ctx.scale_shape = scale.shape
        ctx.scale_dtype = scale.dtype
        ctx.shift_dtype = shift.dtype
        return out

    @staticmethod
    def backward(ctx, do):
        x, sc_c, mean, rstd = ctx.saved_tensors
        do = do.contiguous()
        B, L, C = x.shape
        F = ctx.num_frames
        S_f = ctx.frame_seqlen
        N_SUB = 20 if os.environ.get("FORGEWM_OPT_KERNEL_TUNING", "0") == "1" else 4
        dx = torch.empty_like(x)
        dsc_part = torch.empty((B * F, N_SUB, C), device=x.device, dtype=torch.float32)
        dsh_part = torch.empty((B * F, N_SUB, C), device=x.device, dtype=torch.float32)
        _adaln_bwd_kernel[(B * F, N_SUB)](
            x, sc_c, mean, rstd, do, dx, dsc_part, dsh_part,
            S_f=S_f, C=C, N_SUB=N_SUB, BLOCK_C=ctx.BLOCK_C, num_warps=4,
        )
        d_scale = dsc_part.sum(dim=1).view(ctx.scale_shape).to(ctx.scale_dtype)
        d_shift = dsh_part.sum(dim=1).view(ctx.scale_shape).to(ctx.shift_dtype)
        return dx, d_scale, d_shift, None, None, None


def fused_adaln(x, scale, shift, num_frames: int, frame_seqlen: int, eps: float = 1e-6):
    return _FusedAdaLNFn.apply(x, scale, shift, num_frames, frame_seqlen, eps)


# ---------------------------------------------------------------------------
# 4. Fused Gated Residual: x + (y.unflatten(1, (F, S_f)) * gate).flatten(1, 2)
# ---------------------------------------------------------------------------

@triton.jit
def _gated_res_fwd_kernel(
    X_ptr, Y_ptr, Gate_ptr, Out_ptr,
    S_f: tl.constexpr, C: tl.constexpr, BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    bf_idx = row // S_f
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    x_f = tl.load(X_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    y_f = tl.load(Y_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    g_f = tl.load(Gate_ptr + bf_idx * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    yg = (y_f * g_f).to(Out_ptr.dtype.element_ty).to(tl.float32)
    out = x_f + yg
    tl.store(Out_ptr + row * C + offs_c, out.to(Out_ptr.dtype.element_ty), mask=mask_c)


@triton.jit
def _gated_res_bwd_kernel(
    Y_ptr, Gate_ptr, DO_ptr,
    DY_ptr, DGate_part_ptr,
    S_f: tl.constexpr, C: tl.constexpr,
    N_SUB: tl.constexpr, BLOCK_C: tl.constexpr,
):
    bf_idx = tl.program_id(0)
    sub = tl.program_id(1)
    s_per_sub = tl.cdiv(S_f, N_SUB)
    s_start = sub * s_per_sub
    s_end = tl.minimum(s_start + s_per_sub, S_f)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    g_f = tl.load(Gate_ptr + bf_idx * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    dg_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

    base_row = bf_idx * S_f
    for s in range(s_start, s_end):
        row = base_row + s
        y_f = tl.load(Y_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        do_f = tl.load(DO_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        dg_acc += do_f * y_f
        tl.store(DY_ptr + row * C + offs_c, (do_f * g_f).to(DY_ptr.dtype.element_ty), mask=mask_c)

    tl.store(DGate_part_ptr + (bf_idx * N_SUB + sub) * C + offs_c, dg_acc, mask=mask_c)


class _FusedGatedResidualFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, gate, num_frames: int, frame_seqlen: int):
        x = x.contiguous()
        y = y.contiguous()
        g_c = gate.contiguous()
        B, L, C = x.shape
        assert L == num_frames * frame_seqlen
        BLOCK_C = triton.next_power_of_2(C)
        out = torch.empty_like(x)
        _gated_res_fwd_kernel[(B * L,)](
            x, y, g_c, out, S_f=frame_seqlen, C=C, BLOCK_C=BLOCK_C, num_warps=4,
        )
        ctx.save_for_backward(y, g_c)
        ctx.num_frames = num_frames
        ctx.frame_seqlen = frame_seqlen
        ctx.BLOCK_C = BLOCK_C
        ctx.gate_shape = gate.shape
        ctx.gate_dtype = gate.dtype
        return out

    @staticmethod
    def backward(ctx, do):
        y, g_c = ctx.saved_tensors
        do = do.contiguous()
        B, L, C = y.shape
        F = ctx.num_frames
        S_f = ctx.frame_seqlen
        N_SUB = 16 if os.environ.get("FORGEWM_OPT_KERNEL_TUNING", "0") == "1" else 4
        dy = torch.empty_like(y)
        dg_part = torch.empty((B * F, N_SUB, C), device=y.device, dtype=torch.float32)
        _gated_res_bwd_kernel[(B * F, N_SUB)](
            y, g_c, do, dy, dg_part,
            S_f=S_f, C=C, N_SUB=N_SUB, BLOCK_C=ctx.BLOCK_C, num_warps=4,
        )
        d_gate = dg_part.sum(dim=1).view(ctx.gate_shape).to(ctx.gate_dtype)
        # dx == do (zero-copy!)
        return do, dy, d_gate, None, None


def fused_gated_residual(x, y, gate, num_frames: int, frame_seqlen: int):
    return _FusedGatedResidualFn.apply(x, y, gate, num_frames, frame_seqlen)


# ---------------------------------------------------------------------------
# 5. Memory-saving Fused GELU(tanh) + Linear2 for FFN (saves h only, NOT gelu(h) -> -662 MB/block!)
# ---------------------------------------------------------------------------

@triton.jit
def _gelu_tanh_recompute_and_bwd_kernel(
    H_ptr, DG_ptr, G_out_ptr, DH_out_ptr,
    N_ELEM,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_ELEM

    z = tl.load(H_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dg = tl.load(DG_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    k = 0.7978845608028654  # sqrt(2/pi)
    z_c = tl.maximum(tl.minimum(z, 20.0), -20.0)
    z2 = z_c * z_c
    inner = k * (z_c + 0.044715 * z_c * z2)
    th = tl.extra.cuda.libdevice.tanh(inner)
    g = tl.where(z > 20.0, z, tl.where(z < -20.0, 0.0, 0.5 * z * (1.0 + th)))
    sech2 = 1.0 - th * th
    dgelu_mid = 0.5 * (1.0 + th) + 0.5 * z_c * sech2 * k * (1.0 + 3.0 * 0.044715 * z2)
    dgelu = tl.where(z > 20.0, 1.0, tl.where(z < -20.0, 0.0, dgelu_mid))
    dh = dg * dgelu

    tl.store(G_out_ptr + offs, g.to(G_out_ptr.dtype.element_ty), mask=mask)
    tl.store(DH_out_ptr + offs, dh.to(DH_out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _gelu_tanh_recompute_and_bwd_fast_kernel(
    H_ptr, DG_ptr, G_out_ptr, DH_out_ptr,
    N_ELEM,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_ELEM

    z = tl.load(H_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dg = tl.load(DG_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    k = 0.7978845608028654  # sqrt(2/pi)
    z_c = tl.maximum(tl.minimum(z, 15.0), -15.0)
    z2 = z_c * z_c
    inner = k * (z_c + 0.044715 * z_c * z2)
    sig2 = tl.sigmoid(2.0 * inner)
    g = tl.where(z > 15.0, z, tl.where(z < -15.0, 0.0, z * sig2))
    dgelu_mid = sig2 + z_c * (2.0 * sig2 * (1.0 - sig2)) * k * (1.0 + 3.0 * 0.044715 * z2)
    dgelu = tl.where(z > 15.0, 1.0, tl.where(z < -15.0, 0.0, dgelu_mid))
    dh = dg * dgelu

    tl.store(G_out_ptr + offs, g.to(G_out_ptr.dtype.element_ty), mask=mask)
    tl.store(DH_out_ptr + offs, dh.to(DH_out_ptr.dtype.element_ty), mask=mask)


class _FusedGeluTanhLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, weight, bias):
        # h: [B, S, ffn_dim] -> g = gelu_tanh(h) -> y = F.linear(g, weight, bias)
        # Only saves h (not g!), cutting FFN activation memory in half (-662 MB/block).
        g = torch.nn.functional.gelu(h, approximate='tanh')
        y = torch.nn.functional.linear(g, weight, bias)
        del g
        ctx.save_for_backward(h, weight)
        ctx.has_bias = bias is not None
        return y

    @staticmethod
    def backward(ctx, dy):
        h, weight = ctx.saved_tensors
        orig_shape = h.shape
        ffn_dim = orig_shape[-1]
        dim = dy.shape[-1]
        dy_2d = dy.contiguous().view(-1, dim)

        # 1. dg = dy @ weight  ([M, ffn_dim])
        dg = torch.matmul(dy_2d, weight)

        # 2. Single-pass Triton kernel: recompute g = gelu_tanh(h) AND overwrite dg in-place with dh!
        h_flat = h.contiguous().view(-1)
        dg_flat = dg.view(-1)
        g_tmp = torch.empty_like(h_flat)
        N_ELEM = h_flat.numel()
        if os.environ.get("FORGEWM_OPT_KERNEL_TUNING", "0") == "1":
            BLOCK = 2048
            grid = (triton.cdiv(N_ELEM, BLOCK),)
            _gelu_tanh_recompute_and_bwd_fast_kernel[grid](
                h_flat, dg_flat, g_tmp, dg_flat, N_ELEM=N_ELEM, BLOCK=BLOCK, num_warps=4,
            )
        else:
            BLOCK = 1024
            grid = (triton.cdiv(N_ELEM, BLOCK),)
            _gelu_tanh_recompute_and_bwd_kernel[grid](
                h_flat, dg_flat, g_tmp, dg_flat, N_ELEM=N_ELEM, BLOCK=BLOCK, num_warps=4,
            )

        # 3. dw = dy^T @ g_tmp, db = dy.sum(0)
        dw = torch.matmul(dy_2d.t(), g_tmp.view(-1, ffn_dim))
        del g_tmp
        db = dy_2d.sum(dim=0) if ctx.has_bias else None
        return dg.view(orig_shape), dw, db


def fused_gelu_tanh_linear(h, weight, bias):
    return _FusedGeluTanhLinearFn.apply(h, weight, bias)


# ---------------------------------------------------------------------------
# 6. Deterministic Fused Triton LayerNorm (affine, for norm3 & mouse_mlp[3])
# ---------------------------------------------------------------------------

@triton.jit
def _layernorm_affine_fwd_kernel(
    X_ptr, W_ptr, B_ptr, Y_ptr, Mean_ptr, Rstd_ptr,
    C: tl.constexpr, EPS: tl.constexpr, BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_C)
    mask = cols < C
    x = tl.load(X_ptr + row * C + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(B_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) * (1.0 / C)
    xc = tl.where(mask, x - mean, 0.0)
    rstd = tl.rsqrt(tl.sum(xc * xc, axis=0) * (1.0 / C) + EPS)
    y = xc * rstd * w + b
    tl.store(Y_ptr + row * C + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)
    tl.store(Mean_ptr + row, mean)
    tl.store(Rstd_ptr + row, rstd)


@triton.jit
def _layernorm_affine_bwd_kernel(
    X_ptr, Mean_ptr, Rstd_ptr, W_ptr, DO_ptr, DX_ptr, DW_p, DB_p,
    M, C: tl.constexpr, N_CHUNKS: tl.constexpr, BLOCK_C: tl.constexpr,
):
    cid = tl.program_id(0)
    chunk = (M + N_CHUNKS - 1) // N_CHUNKS
    r0 = cid * chunk
    r1 = tl.minimum(r0 + chunk, M)
    cols = tl.arange(0, BLOCK_C)
    mask = cols < C
    w = tl.load(W_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    db_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for row in range(r0, r1):
        x = tl.load(X_ptr + row * C + cols, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(DO_ptr + row * C + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(Mean_ptr + row)
        rstd = tl.load(Rstd_ptr + row)
        xhat = tl.where(mask, (x - mean) * rstd, 0.0)
        dw_acc += do * xhat
        db_acc += do
        dy = tl.where(mask, do * w, 0.0)
        c1 = tl.sum(dy, axis=0) * (1.0 / C)
        c2 = tl.sum(dy * xhat, axis=0) * (1.0 / C)
        dx = rstd * (dy - c1 - xhat * c2)
        tl.store(DX_ptr + row * C + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask)
    tl.store(DW_p + cid * C + cols, dw_acc, mask=mask)
    tl.store(DB_p + cid * C + cols, db_acc, mask=mask)


class _FusedLayerNormAffineFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps: float):
        x_c = x.contiguous()
        orig_shape = x_c.shape
        C = orig_shape[-1]
        M = x_c.numel() // C
        x_2d = x_c.view(M, C)
        w_c = weight.contiguous()
        b_c = bias.contiguous()
        y_2d = torch.empty_like(x_2d)
        mean = torch.empty((M,), device=x.device, dtype=torch.float32)
        rstd = torch.empty((M,), device=x.device, dtype=torch.float32)
        BLOCK_C = triton.next_power_of_2(C)
        _layernorm_affine_fwd_kernel[(M,)](
            x_2d, w_c, b_c, y_2d, mean, rstd, C=C, EPS=eps, BLOCK_C=BLOCK_C, num_warps=4,
        )
        ctx.save_for_backward(x_2d, mean, rstd, w_c)
        ctx.orig_shape = orig_shape
        ctx.C = C
        ctx.BLOCK_C = BLOCK_C
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = bias.dtype
        return y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, do):
        x_2d, mean, rstd, w_c = ctx.saved_tensors
        M = x_2d.shape[0]
        C = ctx.C
        do_2d = do.contiguous().view(M, C)
        dx_2d = torch.empty_like(x_2d)
        N_CHUNKS = 156
        dw_p = torch.empty((N_CHUNKS, C), device=x_2d.device, dtype=torch.float32)
        db_p = torch.empty((N_CHUNKS, C), device=x_2d.device, dtype=torch.float32)
        _layernorm_affine_bwd_kernel[(N_CHUNKS,)](
            x_2d, mean, rstd, w_c, do_2d, dx_2d, dw_p, db_p,
            M=M, C=C, N_CHUNKS=N_CHUNKS, BLOCK_C=ctx.BLOCK_C, num_warps=4,
        )
        dw = dw_p.sum(dim=0).to(ctx.w_dtype)
        db = db_p.sum(dim=0).to(ctx.b_dtype)
        return dx_2d.view(ctx.orig_shape), dw, db, None


def fused_layernorm_affine(x, weight, bias, eps: float):
    return _FusedLayerNormAffineFn.apply(x, weight, bias, eps)

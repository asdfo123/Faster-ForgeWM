"""Exact FlashAttention-3 Teacher-Forcing Block-Causal Attention (SM90 Hopper).

Mathematically equivalent to `CausalWanModel._prepare_teacher_forcing_mask` over
`x = [clean_0..clean_{N-1}, noisy_0..noisy_{N-1}]` (each block of length `BLK`):
  - Clean block C_b (b=0..N-1) attends to C_0 .. C_b (dense unmasked prefix).
  - Noisy block N_0 attends to N_0 (dense unmasked).
  - Noisy block N_b (b=1..N-1) attends to C_0 .. C_{b-1} UNION N_b, merged via exact
    online softmax LSE combination.

Backward passes the global merged `(out, softmax_lse)` into each partial FA3 backward
call so `D_i = sum(dO_i * O_i)` and `P_ij = exp(Q_i K_j / sqrt(d) - LSE_i)` are exact.
Zero atomics in helper Triton kernels; honors `torch.are_deterministic_algorithms_enabled()`.
"""
import math
import torch
import triton
import triton.language as tl

try:
    import flash_attn_interface as _fa3
    _FA3_IMPORTED = True
except Exception:
    _fa3 = None
    _FA3_IMPORTED = False


def fa3_available() -> bool:
    if not _FA3_IMPORTED or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability()[0] == 9


@triton.jit
def _interleave_q_fwd_kernel(
    Q_ptr, Qint_ptr,
    BLK: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    NBLK: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # Grid: (B * (2*NBLK - 1) * cdiv(BLK, BLOCK_T), H)
    pid0 = tl.program_id(0)
    h = tl.program_id(1)
    n_dst_blks = 2 * NBLK - 1
    tiles_per_blk = tl.cdiv(BLK, BLOCK_T)
    t_tile = pid0 % tiles_per_blk
    rem = pid0 // tiles_per_blk
    dst_blk = rem % n_dst_blks
    b = rem // n_dst_blks

    # Map dst_blk -> src_blk in [0 .. 2*NBLK-1]
    # Even 2*k -> C_k (k); Odd 2*k+1 -> N_{k+1} (NBLK + k + 1)
    is_odd = dst_blk & 1
    k = dst_blk >> 1
    src_blk = tl.where(is_odd == 0, k, NBLK + k + 1)

    offs_t = t_tile * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = offs_t < BLK
    offs_d = tl.arange(0, D)

    src_row = (b * (2 * NBLK) + src_blk) * BLK + offs_t
    dst_row = (b * n_dst_blks + dst_blk) * BLK + offs_t
    src_ptrs = Q_ptr + (src_row[:, None] * H + h) * D + offs_d[None, :]
    dst_ptrs = Qint_ptr + (dst_row[:, None] * H + h) * D + offs_d[None, :]

    val = tl.load(src_ptrs, mask=mask_t[:, None], other=0.0)
    tl.store(dst_ptrs, val, mask=mask_t[:, None])


@triton.jit
def _lse_merge_deinterleave_fwd_kernel(
    Oint_ptr, LSEint_ptr,
    Odiag_ptr, LSEdiag_ptr,
    Out_ptr, LSEout_ptr,
    BLK: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    NBLK: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # Grid: (B * 2*NBLK * cdiv(BLK, BLOCK_T), H)
    # Oint:    [B, 2*NBLK-1, BLK, H, D]
    # LSEint:  [B, 2*NBLK-1, H, BLK] (float32; laid out from per-pair [B, H, 2*BLK] or [B, H, BLK])
    #          Actually for pair k=0..NBLK-2: pair_base = (b*(NBLK-1) + k)*H*2*BLK + h*2*BLK
    #          Wait: simpler if LSEint is passed as [B, H, (2*NBLK-1)*BLK] or [B, 2*NBLK-1, H, BLK]!
    #          Let's pass LSE_pairs [B, NBLK-1, H, 2*BLK] and LSE_c_last [B, H, BLK] -> wait, even cleaner:
    #          Pass LSE_c_p [B, NBLK, H, BLK] and LSE_n_p [B, NBLK-1, H, BLK] or pass LSEint with stride!
    pid0 = tl.program_id(0)
    h = tl.program_id(1)
    n_tot_blks = 2 * NBLK
    tiles_per_blk = tl.cdiv(BLK, BLOCK_T)
    t_tile = pid0 % tiles_per_blk
    rem = pid0 // tiles_per_blk
    dst_blk = rem % n_tot_blks
    b = rem // n_tot_blks

    offs_t = t_tile * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = offs_t < BLK
    offs_d = tl.arange(0, D)

    out_row = (b * n_tot_blks + dst_blk) * BLK + offs_t
    out_ptrs = Out_ptr + (out_row[:, None] * H + h) * D + offs_d[None, :]
    lse_out_ptrs = LSEout_ptr + ((b * n_tot_blks + dst_blk) * H + h) * BLK + offs_t

    n_int_blks = 2 * NBLK - 1
    if dst_blk < NBLK:
        # Clean block C_{dst_blk} -> Oint[2*dst_blk], LSEint[2*dst_blk]
        int_blk = 2 * dst_blk
        int_row = (b * n_int_blks + int_blk) * BLK + offs_t
        val = tl.load(Oint_ptr + (int_row[:, None] * H + h) * D + offs_d[None, :], mask=mask_t[:, None], other=0.0)
        tl.store(out_ptrs, val, mask=mask_t[:, None])
        # LSEint layout: for k = dst_blk < NBLK-1, stored in pair k at offset [0..BLK) -> ((b*n_int_blks + 2*k)*H? No:
        # Pair k has shape [H, 2*BLK]: first BLK is C_k, second BLK is N_{k+1}.
        # Offset in flat [B, (NBLK-1)*2*H*BLK + H*BLK]:
        # pair_off = b * (n_int_blks * H * BLK) + k * (2 * H * BLK) + h * (2 * BLK) + offs_t
        # For last block dst_blk == NBLK-1: offset = b*(n_int_blks*H*BLK) + (NBLK-1)*(2*H*BLK) + h*BLK + offs_t
        if dst_blk < NBLK - 1:
            lse_off = b * (n_int_blks * H * BLK) + dst_blk * (2 * H * BLK) + h * (2 * BLK) + offs_t
        else:
            lse_off = b * (n_int_blks * H * BLK) + (NBLK - 1) * (2 * H * BLK) + h * BLK + offs_t
        lse_val = tl.load(LSEint_ptr + lse_off, mask=mask_t, other=0.0)
        tl.store(lse_out_ptrs, lse_val, mask=mask_t)
    elif dst_blk == NBLK:
        # Noisy block N_0 -> purely diagonal Odiag[0], LSEdiag[0]
        diag_row = (b * NBLK + 0) * BLK + offs_t
        val = tl.load(Odiag_ptr + (diag_row[:, None] * H + h) * D + offs_d[None, :], mask=mask_t[:, None], other=0.0)
        tl.store(out_ptrs, val, mask=mask_t[:, None])
        lse_val = tl.load(LSEdiag_ptr + ((b * NBLK + 0) * H + h) * BLK + offs_t, mask=mask_t, other=0.0)
        tl.store(lse_out_ptrs, lse_val, mask=mask_t)
    else:
        # Noisy block N_{k+1} where k = dst_blk - NBLK - 1 (0 .. NBLK-2)
        k = dst_blk - NBLK - 1
        int_blk = 2 * k + 1
        int_row = (b * n_int_blks + int_blk) * BLK + offs_t
        diag_row = (b * NBLK + (k + 1)) * BLK + offs_t

        o1 = tl.load(Oint_ptr + (int_row[:, None] * H + h) * D + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        o2 = tl.load(Odiag_ptr + (diag_row[:, None] * H + h) * D + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)

        lse1_off = b * (n_int_blks * H * BLK) + k * (2 * H * BLK) + h * (2 * BLK) + BLK + offs_t
        lse1 = tl.load(LSEint_ptr + lse1_off, mask=mask_t, other=-1e20)
        lse2 = tl.load(LSEdiag_ptr + ((b * NBLK + (k + 1)) * H + h) * BLK + offs_t, mask=mask_t, other=-1e20)

        m = tl.maximum(lse1, lse2)
        e1 = tl.exp(lse1 - m)
        e2 = tl.exp(lse2 - m)
        denom = e1 + e2
        inv_d = 1.0 / denom
        w1 = (e1 * inv_d)[:, None]
        w2 = (e2 * inv_d)[:, None]
        merged_o = (w1 * o1 + w2 * o2).to(Out_ptr.dtype.element_ty)
        merged_lse = m + tl.log(denom)

        tl.store(out_ptrs, merged_o, mask=mask_t[:, None])
        tl.store(lse_out_ptrs, merged_lse, mask=mask_t)


@triton.jit
def _interleave_bwd_kernel(
    Q_ptr, O_ptr, DO_ptr, LSE_ptr,
    Qint_ptr, Oint_ptr, DOint_ptr, LSEint_ptr,
    BLK: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    NBLK: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # Grid: (B * (2*NBLK - 1) * cdiv(BLK, BLOCK_T), H)
    pid0 = tl.program_id(0)
    h = tl.program_id(1)
    n_dst_blks = 2 * NBLK - 1
    tiles_per_blk = tl.cdiv(BLK, BLOCK_T)
    t_tile = pid0 % tiles_per_blk
    rem = pid0 // tiles_per_blk
    dst_blk = rem % n_dst_blks
    b = rem // n_dst_blks

    is_odd = dst_blk & 1
    k = dst_blk >> 1
    src_blk = tl.where(is_odd == 0, k, NBLK + k + 1)

    offs_t = t_tile * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = offs_t < BLK
    offs_d = tl.arange(0, D)

    src_row = (b * (2 * NBLK) + src_blk) * BLK + offs_t
    dst_row = (b * n_dst_blks + dst_blk) * BLK + offs_t
    src_idx = (src_row[:, None] * H + h) * D + offs_d[None, :]
    dst_idx = (dst_row[:, None] * H + h) * D + offs_d[None, :]

    tl.store(Qint_ptr + dst_idx, tl.load(Q_ptr + src_idx, mask=mask_t[:, None], other=0.0), mask=mask_t[:, None])
    tl.store(Oint_ptr + dst_idx, tl.load(O_ptr + src_idx, mask=mask_t[:, None], other=0.0), mask=mask_t[:, None])
    tl.store(DOint_ptr + dst_idx, tl.load(DO_ptr + src_idx, mask=mask_t[:, None], other=0.0), mask=mask_t[:, None])

    lse_val = tl.load(LSE_ptr + ((b * (2 * NBLK) + src_blk) * H + h) * BLK + offs_t, mask=mask_t, other=0.0)
    if k < NBLK - 1:
        lse_dst_off = b * (n_dst_blks * H * BLK) + k * (2 * H * BLK) + h * (2 * BLK) + is_odd * BLK + offs_t
    else:
        lse_dst_off = b * (n_dst_blks * H * BLK) + (NBLK - 1) * (2 * H * BLK) + h * BLK + offs_t
    tl.store(LSEint_ptr + lse_dst_off, lse_val, mask=mask_t)


@triton.jit
def _deinterleave_dq_bwd_kernel(
    DQint_ptr, DQdiag_ptr, DQout_ptr,
    BLK: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    NBLK: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # Grid: (B * 2*NBLK * cdiv(BLK, BLOCK_T), H)
    pid0 = tl.program_id(0)
    h = tl.program_id(1)
    n_tot_blks = 2 * NBLK
    n_int_blks = 2 * NBLK - 1
    tiles_per_blk = tl.cdiv(BLK, BLOCK_T)
    t_tile = pid0 % tiles_per_blk
    rem = pid0 // tiles_per_blk
    dst_blk = rem % n_tot_blks
    b = rem // n_tot_blks

    offs_t = t_tile * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = offs_t < BLK
    offs_d = tl.arange(0, D)

    out_row = (b * n_tot_blks + dst_blk) * BLK + offs_t
    out_ptrs = DQout_ptr + (out_row[:, None] * H + h) * D + offs_d[None, :]

    if dst_blk < NBLK:
        int_blk = 2 * dst_blk
        int_row = (b * n_int_blks + int_blk) * BLK + offs_t
        val = tl.load(DQint_ptr + (int_row[:, None] * H + h) * D + offs_d[None, :], mask=mask_t[:, None], other=0.0)
        tl.store(out_ptrs, val, mask=mask_t[:, None])
    elif dst_blk == NBLK:
        diag_row = (b * NBLK + 0) * BLK + offs_t
        val = tl.load(DQdiag_ptr + (diag_row[:, None] * H + h) * D + offs_d[None, :], mask=mask_t[:, None], other=0.0)
        tl.store(out_ptrs, val, mask=mask_t[:, None])
    else:
        k = dst_blk - NBLK - 1
        int_blk = 2 * k + 1
        int_row = (b * n_int_blks + int_blk) * BLK + offs_t
        diag_row = (b * NBLK + (k + 1)) * BLK + offs_t
        v1 = tl.load(DQint_ptr + (int_row[:, None] * H + h) * D + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        v2 = tl.load(DQdiag_ptr + (diag_row[:, None] * H + h) * D + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        tl.store(out_ptrs, (v1 + v2).to(DQout_ptr.dtype.element_ty), mask=mask_t[:, None])


class _FA3TeacherForcingAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, num_blocks: int, block_size: int):
        # q, k, v: [B, 2 * num_blocks * block_size, H, D], contiguous BSHD
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        B, S, H, D = q.shape
        NBLK = num_blocks
        BLK = block_size
        S_half = NBLK * BLK
        assert S == 2 * S_half
        scale = D ** -0.5

        kc = k[:, :S_half]
        vc = v[:, :S_half]
        qn_b = q[:, S_half:].view(B * NBLK, BLK, H, D)
        kn_b = k[:, S_half:].view(B * NBLK, BLK, H, D)
        vn_b = v[:, S_half:].view(B * NBLK, BLK, H, D)

        # 1. Batched diagonal noisy -> noisy [B*NBLK, BLK, H, D]
        on_diag, lse_diag = _fa3._flash_attn_forward(
            qn_b, kn_b, vn_b, None, None, None, None, None, None, None, None, None,
            None, None, None, None, None, None, None, None, None, None, None,
            scale, False,
        )[:2]
        # lse_diag: [B*NBLK, H, BLK] fp32

        # 2. Interleave queries into [B, (2*NBLK-1)*BLK, H, D]
        n_int = 2 * NBLK - 1
        q_int = torch.empty((B, n_int * BLK, H, D), device=q.device, dtype=q.dtype)
        BLOCK_T = 32
        grid_int = (B * n_int * triton.cdiv(BLK, BLOCK_T), H)
        _interleave_q_fwd_kernel[grid_int](
            q, q_int, BLK=BLK, H=H, D=D, NBLK=NBLK, BLOCK_T=BLOCK_T, num_warps=4,
        )

        # 3. Prefix blocks into contiguous o_int and flat lse_int
        o_int = torch.empty_like(q_int)
        lse_int = torch.empty((B * n_int * H * BLK,), device=q.device, dtype=torch.float32)

        for b_idx in range(NBLK - 1):
            qb = q_int[:, 2 * b_idx * BLK : (2 * b_idx + 2) * BLK]
            kb = kc[:, :(b_idx + 1) * BLK]
            vb = vc[:, :(b_idx + 1) * BLK]
            ob = o_int[:, 2 * b_idx * BLK : (2 * b_idx + 2) * BLK]
            _, lseb = _fa3._flash_attn_forward(
                qb, kb, vb, None, None, None, ob, None, None, None, None, None,
                None, None, None, None, None, None, None, None, None, None, None,
                scale, False,
            )[:2]
            # lseb: [B, H, 2*BLK] -> store into lse_int flat slot for pair b_idx
            # For B==1, direct slice copy; handle general B via view
            if B == 1:
                off = b_idx * (2 * H * BLK)
                lse_int[off : off + 2 * H * BLK].copy_(lseb.view(-1))
            else:
                lse_v = lse_int.view(B, n_int * H * BLK)
                off = b_idx * (2 * H * BLK)
                lse_v[:, off : off + 2 * H * BLK].copy_(lseb.reshape(B, 2 * H * BLK))

        # Last clean block C_{NBLK-1}
        qb_last = q_int[:, (n_int - 1) * BLK : n_int * BLK]
        ob_last = o_int[:, (n_int - 1) * BLK : n_int * BLK]
        _, lseb_last = _fa3._flash_attn_forward(
            qb_last, kc, vc, None, None, None, ob_last, None, None, None, None, None,
            None, None, None, None, None, None, None, None, None, None, None,
            scale, False,
        )[:2]
        if B == 1:
            off = (NBLK - 1) * (2 * H * BLK)
            lse_int[off : off + H * BLK].copy_(lseb_last.view(-1))
        else:
            lse_v = lse_int.view(B, n_int * H * BLK)
            off = (NBLK - 1) * (2 * H * BLK)
            lse_v[:, off : off + H * BLK].copy_(lseb_last.reshape(B, H * BLK))

        # 4. Fused Triton LSE merge + de-interleave -> out [B, S, H, D], lse_all [B, 2*NBLK, H, BLK]
        out = torch.empty_like(q)
        lse_all = torch.empty((B, 2 * NBLK, H, BLK), device=q.device, dtype=torch.float32)
        grid_out = (B * 2 * NBLK * triton.cdiv(BLK, BLOCK_T), H)
        _lse_merge_deinterleave_fwd_kernel[grid_out](
            o_int, lse_int, on_diag, lse_diag, out, lse_all,
            BLK=BLK, H=H, D=D, NBLK=NBLK, BLOCK_T=BLOCK_T, num_warps=4,
        )

        ctx.save_for_backward(q, k, v, out, lse_all)
        ctx.num_blocks = NBLK
        ctx.block_size = BLK
        return out

    @staticmethod
    def backward(ctx, do):
        q, k, v, out, lse_all = ctx.saved_tensors
        NBLK = ctx.num_blocks
        BLK = ctx.block_size
        do = do.contiguous()
        B, S, H, D = q.shape
        S_half = NBLK * BLK
        n_int = 2 * NBLK - 1
        scale = D ** -0.5
        det = torch.are_deterministic_algorithms_enabled()

        kc = k[:, :S_half]
        vc = v[:, :S_half]

        # 1. Batched diagonal noisy -> noisy backward using GLOBAL (out_n, lse_n)
        qn_b = q[:, S_half:].view(B * NBLK, BLK, H, D)
        kn_b = k[:, S_half:].view(B * NBLK, BLK, H, D)
        vn_b = v[:, S_half:].view(B * NBLK, BLK, H, D)
        on_b = out[:, S_half:].view(B * NBLK, BLK, H, D)
        don_b = do[:, S_half:].view(B * NBLK, BLK, H, D)
        lse_n_b = lse_all[:, NBLK:].reshape(B * NBLK, H, BLK).contiguous()

        dqn_diag = torch.empty_like(qn_b)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        dkn_b = dk[:, S_half:].view(B * NBLK, BLK, H, D)
        dvn_b = dv[:, S_half:].view(B * NBLK, BLK, H, D)
        _fa3._flash_attn_backward(
            don_b, qn_b, kn_b, vn_b, on_b, lse_n_b,
            None, None, None, None, None, None,
            dqn_diag, dkn_b, dvn_b,
            scale, False, (-1, -1), 0.0, det,
        )

        # 2. Fused interleave q, out, do, lse_all -> contiguous pairs for prefix backward
        q_int = torch.empty((B, n_int * BLK, H, D), device=q.device, dtype=q.dtype)
        o_int = torch.empty_like(q_int)
        do_int = torch.empty_like(q_int)
        lse_int = torch.empty((B * n_int * H * BLK,), device=q.device, dtype=torch.float32)

        BLOCK_T = 32
        grid_int = (B * n_int * triton.cdiv(BLK, BLOCK_T), H)
        _interleave_bwd_kernel[grid_int](
            q, out, do, lse_all,
            q_int, o_int, do_int, lse_int,
            BLK=BLK, H=H, D=D, NBLK=NBLK, BLOCK_T=BLOCK_T, num_warps=4,
        )

        dq_int = torch.empty_like(q_int)
        dkc = dk[:, :S_half]
        dvc = dv[:, :S_half]

        # Run last block C_{NBLK-1} FIRST directly into dkc, dvc (zero init, zero add!)
        off_last = (NBLK - 1) * (2 * H * BLK)
        lse_last = (
            lse_int[off_last : off_last + H * BLK].view(1, H, BLK)
            if B == 1
            else lse_int.view(B, n_int * H * BLK)[:, off_last : off_last + H * BLK].reshape(B, H, BLK).contiguous()
        )
        _fa3._flash_attn_backward(
            do_int[:, (n_int - 1) * BLK : n_int * BLK],
            q_int[:, (n_int - 1) * BLK : n_int * BLK],
            kc, vc,
            o_int[:, (n_int - 1) * BLK : n_int * BLK],
            lse_last,
            None, None, None, None, None, None,
            dq_int[:, (n_int - 1) * BLK : n_int * BLK],
            dkc, dvc,
            scale, False, (-1, -1), 0.0, det,
        )

        # Reusable scratch for prefix dk, dv (size (NBLK-1)*BLK)
        dk_tmp = torch.empty((B, (NBLK - 1) * BLK, H, D), device=q.device, dtype=q.dtype)
        dv_tmp = torch.empty_like(dk_tmp)
        lse_v = lse_int.view(B, n_int * H * BLK)

        for b_idx in range(NBLK - 2, -1, -1):
            q_sl = slice(2 * b_idx * BLK, (2 * b_idx + 2) * BLK)
            kv_len = (b_idx + 1) * BLK
            off = b_idx * (2 * H * BLK)
            lseb = (
                lse_int[off : off + 2 * H * BLK].view(1, H, 2 * BLK)
                if B == 1
                else lse_v[:, off : off + 2 * H * BLK].reshape(B, H, 2 * BLK).contiguous()
            )
            dkb = dk_tmp[:, :kv_len]
            dvb = dv_tmp[:, :kv_len]
            _fa3._flash_attn_backward(
                do_int[:, q_sl],
                q_int[:, q_sl],
                kc[:, :kv_len],
                vc[:, :kv_len],
                o_int[:, q_sl],
                lseb,
                None, None, None, None, None, None,
                dq_int[:, q_sl],
                dkb, dvb,
                scale, False, (-1, -1), 0.0, det,
            )
            dkc[:, :kv_len].add_(dkb)
            dvc[:, :kv_len].add_(dvb)

        # 3. Fused de-interleave + add dqn_diag -> final dq
        dq = torch.empty_like(q)
        grid_out = (B * 2 * NBLK * triton.cdiv(BLK, BLOCK_T), H)
        _deinterleave_dq_bwd_kernel[grid_out](
            dq_int, dqn_diag, dq,
            BLK=BLK, H=H, D=D, NBLK=NBLK, BLOCK_T=BLOCK_T, num_warps=4,
        )
        return dq, dk, dv, None, None


def fa3_teacher_forcing_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_blocks: int,
    block_size: int,
) -> torch.Tensor:
    return _FA3TeacherForcingAttentionFn.apply(q, k, v, num_blocks, block_size)

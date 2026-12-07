"""Fast algebraically-exact channels_last_3d / frame-exact VAE encode & 1-frame decode.

Enabled only when FORGEWM_OPT_VAE_FAST_CONV=1.
Optimizations:
1. Algebraic per-conv frame-exact prefix caching for encode_zero_padded:
   Since frames t >= 1 of [first_frame, zeros...] are identical, by causal induction
   each CausalConv3d(k_t=3) expands the active prefix by at most +2 frames and every
   downsample3d(stride=2) halves it, while all trailing frames equal a single cached
   1-frame steady-state tensor calibrated in ~300ms with <20 MiB VRAM and zero RNG.
2. Persistent channels_last_3d (NDHWC) / channels_last (NHWC) weights with direct
   spatial padding in F.conv3d / F.conv2d (zero spatial F.pad copies, zero cuDNN
   layout transposes).
3. 2D-tiled fused Triton NDHWC RMS_norm (+ optional SiLU) kernel.
4. For C_in >= 192, C_out >= 384 CausalConv3d(3x3x3), causal 3xF.conv2d decomposition
   beats F.conv3d on H20 and skips left-zero temporal taps.
5. For 1-frame decode (T=1), causal pad_t=2 places zeros at taps 0 and 1, so every
   CausalConv3d(3x3x3) collapses algebraically into a single F.conv2d using tap w[:,:,2]
   (3x exact FLOP reduction).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _ndhwc_rmsnorm_silu_2d_kernel(
    X_ptr, G_ptr, O_ptr,
    N_PIX, C, SCALE,
    APPLY_SILU: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_C)
    rmask = rows < N_PIX
    cmask = cols < C
    mask = rmask[:, None] & cmask[None, :]

    x = tl.load(X_ptr + rows[:, None] * C + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + cols, mask=cmask, other=0.0).to(tl.float32)

    norm_sq = tl.sum(x * x, axis=1)
    # Match PyTorch BF16 F.normalize(x, dim=1) * scale * gamma + SiLU rounding to avoid bias
    out_ty = O_ptr.dtype.element_ty
    denom = tl.sqrt(norm_sq).to(out_ty).to(tl.float32)
    denom = tl.maximum(denom, 1e-12)
    y = (x / denom[:, None]).to(out_ty).to(tl.float32)
    y = (y * SCALE).to(out_ty).to(tl.float32)
    y = (y * g[None, :]).to(out_ty)
    if APPLY_SILU:
        yf = y.to(tl.float32)
        y = (yf * tl.sigmoid(yf)).to(out_ty)

    tl.store(O_ptr + rows[:, None] * C + cols[None, :], y, mask=mask)


def _get_flat_gamma(norm_mod, device, dtype):
    g = getattr(norm_mod, "_opt_gamma_flat", None)
    if g is None or g.device != device or g.dtype != dtype:
        g = norm_mod.gamma.reshape(-1).to(device=device, dtype=dtype).contiguous()
        norm_mod._opt_gamma_flat = g
    return g


def rmsnorm_ndhwc(x: torch.Tensor, norm_mod, apply_silu: bool = False) -> torch.Tensor:
    B, C, T, H, W = x.shape
    N_PIX = B * T * H * W
    out = torch.empty((B, C, T, H, W), device=x.device, dtype=x.dtype, memory_format=torch.channels_last_3d)
    gamma = _get_flat_gamma(norm_mod, x.device, x.dtype)
    BLOCK_C = triton.next_power_of_2(C)
    BLOCK_M = 8 if BLOCK_C <= 128 else (4 if BLOCK_C <= 256 else 2)
    _ndhwc_rmsnorm_silu_2d_kernel[(triton.cdiv(N_PIX, BLOCK_M),)](
        x, gamma, out, N_PIX=N_PIX, C=C, SCALE=float(norm_mod.scale),
        APPLY_SILU=apply_silu, BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, num_warps=4,
    )
    return out


def rmsnorm_nhwc(x: torch.Tensor, norm_mod, apply_silu: bool = False) -> torch.Tensor:
    B, C, H, W = x.shape
    N_PIX = B * H * W
    out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    gamma = _get_flat_gamma(norm_mod, x.device, x.dtype)
    BLOCK_C = triton.next_power_of_2(C)
    BLOCK_M = 8 if BLOCK_C <= 128 else (4 if BLOCK_C <= 256 else 2)
    _ndhwc_rmsnorm_silu_2d_kernel[(triton.cdiv(N_PIX, BLOCK_M),)](
        x, gamma, out, N_PIX=N_PIX, C=C, SCALE=float(norm_mod.scale),
        APPLY_SILU=apply_silu, BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, num_warps=4,
    )
    return out


def _prepare_fast_weights(vae, device, dtype):
    key = (device, dtype)
    if getattr(vae, "_opt_fast_weights_key", None) == key:
        return
    for m in vae.modules():
        if isinstance(m, nn.Conv3d):
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last_3d)
            if m.kernel_size == (3, 3, 3):
                # Cache 2D slices for C>=384 causal 3xconv2d and 1-frame decode tap-2 conv2d
                m._opt_w2d_t2 = m.weight[:, :, 2].contiguous(memory_format=torch.channels_last)
                if m.in_channels >= 192 and m.out_channels >= 384:
                    m._opt_w2d = (
                        m.weight[:, :, 0].contiguous(memory_format=torch.channels_last),
                        m.weight[:, :, 1].contiguous(memory_format=torch.channels_last),
                        m._opt_w2d_t2,
                    )
            elif m.kernel_size == (1, 1, 1):
                m._opt_w2d_t0 = m.weight[:, :, 0].contiguous(memory_format=torch.channels_last)
        elif isinstance(m, nn.Conv2d):
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
    vae._opt_fast_weights_key = key


def _conv3d_causal(conv, x: torch.Tensor, c_in=None, t_out=None, use_3x2d: bool = False) -> torch.Tensor:
    B, C, T_in, H, W = x.shape
    pad_w, _, pad_h, _, pad_t, _ = conv._padding
    if t_out is None:
        t_out = T_in
    if use_3x2d and pad_t == 2 and conv.kernel_size == (3, 3, 3) and conv.stride == (1, 1, 1):
        if t_out > T_in:
            x_ext = torch.empty((B, C, t_out, H, W), device=x.device, dtype=x.dtype, memory_format=torch.channels_last_3d)
            x_ext[:, :, :T_in].copy_(x)
            for k in range(T_in, t_out):
                x_ext[:, :, k:k + 1].copy_(c_in)
        else:
            x_ext = x[:, :, :t_out]
        w0, w1, w2 = conv._opt_w2d
        x2d = x_ext.permute(0, 2, 3, 4, 1).reshape(B * t_out, H, W, C).permute(0, 3, 1, 2)
        out2d = F.conv2d(x2d, w2, conv.bias, padding=(pad_h, pad_w))
        if t_out > 1:
            out2d[1:].add_(F.conv2d(x2d[:-1], w1, None, padding=(pad_h, pad_w)))
        if t_out > 2:
            out2d[2:].add_(F.conv2d(x2d[:-2], w0, None, padding=(pad_h, pad_w)))
        C_out = out2d.shape[1]
        return out2d.permute(0, 2, 3, 1).reshape(B, t_out, H, W, C_out).permute(0, 4, 1, 2, 3)

    if pad_t > 0 or t_out > T_in:
        T_tot = pad_t + t_out
        x_pad = torch.empty((B, C, T_tot, H, W), device=x.device, dtype=x.dtype, memory_format=torch.channels_last_3d)
        if pad_t > 0:
            x_pad[:, :, :pad_t].zero_()
        n_copy = min(T_in, t_out)
        x_pad[:, :, pad_t:pad_t + n_copy].copy_(x[:, :, :n_copy])
        for k in range(n_copy, t_out):
            x_pad[:, :, pad_t + k:pad_t + k + 1].copy_(c_in)
        x = x_pad
    return F.conv3d(
        x, conv.weight, conv.bias,
        stride=conv.stride, padding=(0, pad_h, pad_w),
        dilation=conv.dilation, groups=conv.groups,
    )


def _conv3d_const(conv, c_in: torch.Tensor) -> torch.Tensor:
    pad_w, _, pad_h, _, _, _ = conv._padding
    kt = conv.kernel_size[0]
    if kt == 1:
        return F.conv3d(
            c_in, conv.weight, conv.bias,
            stride=(1, conv.stride[1], conv.stride[2]),
            padding=(0, pad_h, pad_w),
        )
    c_rep = c_in.expand(-1, -1, kt, -1, -1).contiguous(memory_format=torch.channels_last_3d)
    return F.conv3d(
        c_rep, conv.weight, conv.bias,
        stride=(1, conv.stride[1], conv.stride[2]),
        padding=(0, pad_h, pad_w),
    )


def _build_frame_exact_consts(vae, H: int, W: int, device, dtype):
    from wan.modules.vae import ResidualBlock
    enc = vae.encoder
    c = torch.empty((1, 3, 1, H, W), device=device, dtype=dtype, memory_format=torch.channels_last_3d)
    c.zero_()
    consts = {"in": c}
    c = _conv3d_const(enc.conv1, c)
    consts["conv1"] = c
    for li, layer in enumerate(enc.downsamples):
        if isinstance(layer, ResidualBlock):
            c_sc = c if isinstance(layer.shortcut, nn.Identity) else _conv3d_const(layer.shortcut, c)
            c_n1 = rmsnorm_ndhwc(c, layer.residual[0], apply_silu=True)
            c_c1 = _conv3d_const(layer.residual[2], c_n1)
            c_n2 = rmsnorm_ndhwc(c_c1, layer.residual[3], apply_silu=True)
            c_c2 = _conv3d_const(layer.residual[6], c_n2)
            c = (c_c2 + c_sc).contiguous(memory_format=torch.channels_last_3d)
            consts[f"d{li}"] = (c_sc, c_n1, c_c1, c_n2, c)
        else:
            B, C, _, h, w = c.shape
            x2d = c.permute(0, 2, 3, 4, 1).reshape(B, h, w, C).permute(0, 3, 1, 2)
            y2d = layer.resample[1](F.pad(x2d, (0, 1, 0, 1)))
            _, C2, h2, w2 = y2d.shape
            c_mid = (
                y2d.permute(0, 2, 3, 1)
                .reshape(B, 1, h2, w2, C2)
                .permute(0, 4, 1, 2, 3)
                .contiguous(memory_format=torch.channels_last_3d)
            )
            c = _conv3d_const(layer.time_conv, c_mid) if layer.mode == "downsample3d" else c_mid
            consts[f"d{li}"] = (c_mid, c)

    # middle blocks (in case T_in entering middle is < T_max)
    for mi, layer in enumerate(enc.middle):
        if isinstance(layer, ResidualBlock):
            c_sc = c if isinstance(layer.shortcut, nn.Identity) else _conv3d_const(layer.shortcut, c)
            c_n1 = rmsnorm_ndhwc(c, layer.residual[0], apply_silu=True)
            c_c1 = _conv3d_const(layer.residual[2], c_n1)
            c_n2 = rmsnorm_ndhwc(c_c1, layer.residual[3], apply_silu=True)
            c_c2 = _conv3d_const(layer.residual[6], c_n2)
            c = (c_c2 + c_sc).contiguous(memory_format=torch.channels_last_3d)
            consts[f"m{mi}"] = (c_sc, c_n1, c_c1, c_n2, c)
        else:
            c = _fast_attn_3d(layer, c)
            consts[f"m{mi}"] = c
    return consts


def _fast_resblock_3d(rb, x: torch.Tensor, t_max: int, c_tuple) -> torch.Tensor:
    c_sc, c_n1, _, c_n2, *_ = c_tuple
    T_in = x.shape[2]
    h = x if isinstance(rb.shortcut, nn.Identity) else _conv3d_causal(rb.shortcut, x)
    y1_in = rmsnorm_ndhwc(x, rb.residual[0], apply_silu=True)
    T_a = min(t_max, T_in + 2)
    y1 = _conv3d_causal(
        rb.residual[2], y1_in, c_in=c_n1, t_out=T_a,
        use_3x2d=hasattr(rb.residual[2], "_opt_w2d"),
    )
    y2_in = rmsnorm_ndhwc(y1, rb.residual[3], apply_silu=True)
    T_b = min(t_max, T_a + 2)
    y2 = _conv3d_causal(
        rb.residual[6], y2_in, c_in=c_n2, t_out=T_b,
        use_3x2d=hasattr(rb.residual[6], "_opt_w2d"),
    )
    y2[:, :, :T_in].add_(h)
    if T_b > T_in:
        y2[:, :, T_in:].add_(c_sc)
    return y2


def _fast_resample_down_3d(rs, x: torch.Tensor, t_max: int, c_tuple):
    c_mid, _ = c_tuple
    B, C, T_in, H, W = x.shape
    x2d = x.permute(0, 2, 3, 4, 1).reshape(B * T_in, H, W, C).permute(0, 3, 1, 2)
    y2d = rs.resample[1](F.pad(x2d, (0, 1, 0, 1)))
    _, C2, H2, W2 = y2d.shape
    y = y2d.permute(0, 2, 3, 1).reshape(B, T_in, H2, W2, C2).permute(0, 4, 1, 2, 3)
    if rs.mode == "downsample3d":
        t_max_new = 1 + (t_max - 1) // 2
        T_out = min(t_max_new, 1 + (T_in + 1) // 2)
        T_need = 2 * (T_out - 1) + 1
        if T_need > T_in:
            y_ext = torch.empty((B, C2, T_need, H2, W2), device=y.device, dtype=y.dtype, memory_format=torch.channels_last_3d)
            y_ext[:, :, :T_in].copy_(y)
            for k in range(T_in, T_need):
                y_ext[:, :, k:k + 1].copy_(c_mid)
        else:
            y_ext = y[:, :, :T_need]
        y_rest = F.conv3d(y_ext, rs.time_conv.weight, rs.time_conv.bias, stride=(2, 1, 1), padding=(0, 0, 0))
        out = torch.empty((B, C2, T_out, H2, W2), device=y.device, dtype=y.dtype, memory_format=torch.channels_last_3d)
        out[:, :, :1].copy_(y[:, :, :1])
        out[:, :, 1:].copy_(y_rest)
        return out, t_max_new
    return y, t_max


def _fast_attn_3d(ab, x: torch.Tensor) -> torch.Tensor:
    B, C, T, H, W = x.shape
    y = rmsnorm_ndhwc(x, ab.norm, apply_silu=False)
    y2d = y.permute(0, 2, 3, 4, 1).reshape(B * T, H, W, C).permute(0, 3, 1, 2)
    qkv = ab.to_qkv(y2d)
    q, k, v = qkv.permute(0, 2, 3, 1).reshape(B * T, 1, H * W, 3 * C).chunk(3, dim=-1)
    o = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous())
    o2d = ab.proj(o.squeeze(1).reshape(B * T, H, W, C).permute(0, 3, 1, 2))
    out = o2d.permute(0, 2, 3, 1).reshape(B, T, H, W, C).permute(0, 4, 1, 2, 3)
    return out + x


def fast_encode_zero_padded(vae, first_frame: torch.Tensor, num_pixel_frames: int, scale):
    """Frame-exact stage-batched channels_last_3d causal encode of [first_frame, zeros...]."""
    from wan.modules.vae import ResidualBlock
    B, C, T0, H, W = first_frame.shape
    device, dtype = first_frame.device, first_frame.dtype
    _prepare_fast_weights(vae, device, dtype)

    cache = getattr(vae, "_opt_frame_exact_cache", None)
    if cache is None:
        cache = {}
        vae._opt_frame_exact_cache = cache
    key = (H, W, device, dtype)
    consts = cache.get(key)
    if consts is None:
        consts = _build_frame_exact_consts(vae, H, W, device, dtype)
        cache[key] = consts

    enc = vae.encoder
    t_max = num_pixel_frames
    x = first_frame.contiguous(memory_format=torch.channels_last_3d)
    x = _conv3d_causal(enc.conv1, x, c_in=consts["in"], t_out=min(t_max, 3))

    for li, layer in enumerate(enc.downsamples):
        if isinstance(layer, ResidualBlock):
            x = _fast_resblock_3d(layer, x, t_max, consts[f"d{li}"])
        else:
            x, t_max = _fast_resample_down_3d(layer, x, t_max, consts[f"d{li}"])

    for mi, layer in enumerate(enc.middle):
        if isinstance(layer, ResidualBlock):
            x = _fast_resblock_3d(layer, x, t_max, consts[f"m{mi}"])
        else:
            x = _fast_attn_3d(layer, x)

    # If x still has fewer than t_max frames (e.g. very long num_pixel_frames), pad tail before head
    if x.shape[2] < t_max:
        c_tail = consts[f"m{len(enc.middle) - 1}"]
        if isinstance(c_tail, tuple):
            c_tail = c_tail[-1]
        T_cur = x.shape[2]
        x_full = torch.empty((B, x.shape[1], t_max, x.shape[3], x.shape[4]), device=device, dtype=dtype, memory_format=torch.channels_last_3d)
        x_full[:, :, :T_cur].copy_(x)
        for k in range(T_cur, t_max):
            x_full[:, :, k:k + 1].copy_(c_tail)
        x = x_full

    x = rmsnorm_ndhwc(x, enc.head[0], apply_silu=True)
    x = _conv3d_causal(enc.head[2], x, use_3x2d=False)
    mu, _ = _conv3d_causal(vae.conv1, x).chunk(2, dim=1)
    if isinstance(scale[0], torch.Tensor):
        mu = (mu - scale[0].view(1, vae.z_dim, 1, 1, 1)) * scale[1].view(1, vae.z_dim, 1, 1, 1)
    else:
        mu = (mu - scale[0]) * scale[1]
    return mu.contiguous()


def _conv2d_from_causal3d_1f(conv, x2d: torch.Tensor) -> torch.Tensor:
    """Exact 1-frame evaluation of CausalConv3d: left temporal pad is zero, so only tap t=2 (or 0) contributes."""
    pad_w, _, pad_h, _, _, _ = conv._padding
    w2d = conv._opt_w2d_t2 if conv.kernel_size[0] == 3 else conv._opt_w2d_t0
    return F.conv2d(
        x2d, w2d, conv.bias,
        stride=(conv.stride[1], conv.stride[2]),
        padding=(pad_h, pad_w),
        dilation=(conv.dilation[1], conv.dilation[2]),
        groups=conv.groups,
    )


def _fast_resblock_dec_1f(rb, x2d: torch.Tensor) -> torch.Tensor:
    h = x2d if isinstance(rb.shortcut, nn.Identity) else _conv2d_from_causal3d_1f(rb.shortcut, x2d)
    y = rmsnorm_nhwc(x2d, rb.residual[0], apply_silu=True)
    y = _conv2d_from_causal3d_1f(rb.residual[2], y)
    y = rmsnorm_nhwc(y, rb.residual[3], apply_silu=True)
    y = _conv2d_from_causal3d_1f(rb.residual[6], y)
    return y + h


def _fast_attn_dec_1f(ab, x2d: torch.Tensor) -> torch.Tensor:
    B, C, H, W = x2d.shape
    y = rmsnorm_nhwc(x2d, ab.norm, apply_silu=False)
    qkv = ab.to_qkv(y)
    q, k, v = qkv.permute(0, 2, 3, 1).reshape(B, 1, H * W, 3 * C).chunk(3, dim=-1)
    o = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous())
    o2d = ab.proj(o.squeeze(1).reshape(B, H, W, C).permute(0, 3, 1, 2))
    return o2d + x2d


def _fast_resample_dec_1f(rs, x2d: torch.Tensor) -> torch.Tensor:
    # For T=1 (first chunk), upsample3d sets feat_cache[idx] = 'Rep' and skips time_conv,
    # executing the exact same 2D nearest-upsample + Conv2d as upsample2d.
    if rs.mode in ("upsample2d", "upsample3d"):
        x2d = F.interpolate(x2d, scale_factor=(2.0, 2.0), mode="nearest")
        return rs.resample[1](x2d)
    return x2d


def fast_decode_1f(vae, z: torch.Tensor, scale) -> torch.Tensor:
    """Exact 1-frame (T=1) NHWC decode: collapses 3D causal convs into 2D convs (3x fewer FLOPs)."""
    from wan.modules.vae import ResidualBlock
    device, dtype = z.device, z.dtype
    _prepare_fast_weights(vae, device, dtype)

    if isinstance(scale[0], torch.Tensor):
        z = z / scale[1].view(1, vae.z_dim, 1, 1, 1) + scale[0].view(1, vae.z_dim, 1, 1, 1)
    else:
        z = z / scale[1] + scale[0]

    # [B, C, 1, H, W] -> [B, C, H, W] channels_last (NHWC)
    x2d = z.squeeze(2).contiguous(memory_format=torch.channels_last)
    x2d = _conv2d_from_causal3d_1f(vae.conv2, x2d)

    dec = vae.decoder
    x2d = _conv2d_from_causal3d_1f(dec.conv1, x2d)
    for layer in dec.middle:
        if isinstance(layer, ResidualBlock):
            x2d = _fast_resblock_dec_1f(layer, x2d)
        else:
            x2d = _fast_attn_dec_1f(layer, x2d)
    for layer in dec.upsamples:
        if isinstance(layer, ResidualBlock):
            x2d = _fast_resblock_dec_1f(layer, x2d)
        else:
            x2d = _fast_resample_dec_1f(layer, x2d)
    x2d = rmsnorm_nhwc(x2d, dec.head[0], apply_silu=True)
    x2d = _conv2d_from_causal3d_1f(dec.head[2], x2d)
    return x2d.contiguous().unsqueeze(2)

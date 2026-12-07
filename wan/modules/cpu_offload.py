"""Async double-buffered pinned-CPU activation offloader for CausalWanModel blocks.

Uses dedicated D2H and H2D CUDA copy streams over PCIe Gen5 (51+ GB/s per GPU on H20)
with persistent pre-allocated pinned host buffers (zero cudaHostAlloc in steady state)
and 1-block-ahead backward prefetch hooks.

Strictly preserves exact tensor bytes (bitwise identical to uncheckpointed GPU execution)
while allowing ZERO gradient checkpointing across all 30 transformer blocks within 96 GiB VRAM.
"""
import torch


class AsyncBlockOffloader:
    def __init__(self, device: torch.device, min_bytes: int = 60_000_000, cap_bytes_per_block: int = 2_200_000_000):
        self.device = device
        self.min_bytes = min_bytes
        self.cap_bytes_per_block = cap_bytes_per_block
        self.d2h_stream = torch.cuda.Stream(device=device)
        self.h2d_stream = torch.cuda.Stream(device=device)
        # Persistent pinned host buffers keyed by (block_idx, slot_idx) -> 1D pinned tensor
        self._pinned_pool = {}
        # Per-step active state
        self._blocks = {}
        self._prefetched = set()
        self._block_last_d2h = {}

    def reset_step(self):
        # Release any lingering GPU refs from a previous aborted step, keep pinned pool
        self._blocks.clear()
        self._prefetched.clear()
        self._block_last_d2h.clear()

    def wait_d2h_lag(self, block_idx: int, lag: int = 2):
        """Ensure GPU memory from block (block_idx - lag) finished D2H and can be recycled."""
        ev = self._block_last_d2h.get(block_idx - lag)
        if ev is not None:
            torch.cuda.current_stream(self.device).wait_event(ev)

    def _get_pinned(self, block_idx: int, slot_idx: int, numel: int, dtype: torch.dtype):
        key = (block_idx, slot_idx)
        entry = self._pinned_pool.get(key)
        if entry is not None:
            buf, last_ev_h2d = entry
            if buf.numel() == numel and buf.dtype == dtype:
                return buf, last_ev_h2d
        buf = torch.empty((numel,), dtype=dtype, device='cpu', pin_memory=True)
        self._pinned_pool[key] = (buf, None)
        return buf, None

    def make_block_hooks(self, block_idx: int):
        slots = []
        self._blocks[block_idx] = slots
        state = {'bytes': 0}
        # Small live-reference window: holding a strong ref to the last few
        # packed tensors guarantees their data_ptr cannot be recycled by the
        # caching allocator while they are in this window, making dedup of
        # back-to-back saves (e.g. Q/K/V sharing x_sa_in) 100% safe.
        # Caller clears this window immediately after block forward returns.
        live_recent = []  # list of (tensor, slot_idx)

        def clear_live():
            live_recent.clear()

        def pack_hook(tensor: torch.Tensor):
            if (
                not isinstance(tensor, torch.Tensor)
                or isinstance(tensor, torch.nn.Parameter)
                or not tensor.is_cuda
                or tensor.ndim < 2
                or not tensor.is_contiguous()
            ):
                return ('gpu', tensor)

            nbytes = tensor.numel() * tensor.element_size()
            if nbytes < self.min_bytes:
                return ('gpu', tensor)

            t_ptr = tensor.data_ptr()
            t_numel = tensor.numel()
            t_dtype = tensor.dtype
            t_ver = tensor._version
            for prev_t, prev_sidx in live_recent:
                if (
                    prev_t.data_ptr() == t_ptr
                    and prev_t.numel() == t_numel
                    and prev_t.dtype == t_dtype
                    and prev_t._version == t_ver
                ):
                    slots[prev_sidx]['refcount'] += 1
                    return ('cpu', block_idx, prev_sidx, tuple(tensor.shape))

            if state['bytes'] + nbytes > self.cap_bytes_per_block:
                return ('gpu', tensor)

            slot_idx = len(slots)
            state['bytes'] += nbytes

            cpu_buf, prev_ev_h2d = self._get_pinned(block_idx, slot_idx, t_numel, t_dtype)
            cur_stream = torch.cuda.current_stream(self.device)
            ev_ready = torch.cuda.Event()
            ev_ready.record(cur_stream)

            with torch.cuda.stream(self.d2h_stream):
                if prev_ev_h2d is not None:
                    self.d2h_stream.wait_event(prev_ev_h2d)
                self.d2h_stream.wait_event(ev_ready)
                cpu_buf.copy_(tensor.reshape(-1), non_blocking=True)
                ev_d2h = torch.cuda.Event()
                ev_d2h.record(self.d2h_stream)

            tensor.record_stream(self.d2h_stream)
            self._block_last_d2h[block_idx] = ev_d2h
            slots.append({
                'cpu': cpu_buf,
                'ev_d2h': ev_d2h,
                'gpu': None,
                'ev_h2d': None,
                'refcount': 1,
            })
            live_recent.append((tensor, slot_idx))
            if len(live_recent) > 6:
                live_recent.pop(0)
            return ('cpu', block_idx, slot_idx, tuple(tensor.shape))

        def unpack_hook(packed):
            if packed[0] == 'gpu':
                return packed[1]
            _, bi, sidx, shape = packed
            if bi not in self._prefetched:
                self.prefetch_block(bi)
            slot = self._blocks[bi][sidx]
            cur_stream = torch.cuda.current_stream(self.device)
            ev_h2d = slot['ev_h2d']
            if ev_h2d is not None:
                cur_stream.wait_event(ev_h2d)
                slot['ev_h2d'] = None
            g = slot['gpu']
            if g is None:
                if slot['ev_d2h'] is not None:
                    cur_stream.wait_event(slot['ev_d2h'])
                    slot['ev_d2h'] = None
                cpu_buf = slot['cpu']
                g = torch.empty((cpu_buf.numel(),), dtype=cpu_buf.dtype, device=self.device)
                g.copy_(cpu_buf, non_blocking=True)
                ev_fb = torch.cuda.Event()
                ev_fb.record(cur_stream)
                self._pinned_pool[(bi, sidx)] = (cpu_buf, ev_fb)
                return g.view(shape)
            g.record_stream(cur_stream)
            slot['refcount'] -= 1
            if slot['refcount'] <= 0:
                slot['gpu'] = None
            return g.view(shape)

        return pack_hook, unpack_hook, clear_live

    def prefetch_block(self, block_idx: int):
        if block_idx in self._prefetched:
            return
        slots = self._blocks.get(block_idx)
        if not slots:
            self._prefetched.add(block_idx)
            return
        self._prefetched.add(block_idx)
        with torch.cuda.stream(self.h2d_stream):
            for sidx, slot in enumerate(slots):
                if slot['ev_d2h'] is not None:
                    self.h2d_stream.wait_event(slot['ev_d2h'])
                    slot['ev_d2h'] = None
                cpu_buf = slot['cpu']
                g = torch.empty((cpu_buf.numel(),), dtype=cpu_buf.dtype, device=self.device)
                g.copy_(cpu_buf, non_blocking=True)
                ev_h2d = torch.cuda.Event()
                ev_h2d.record(self.h2d_stream)
                slot['gpu'] = g
                slot['ev_h2d'] = ev_h2d
                # Record last H2D completion event on pinned pool so next step's D2H won't clobber
                self._pinned_pool[(block_idx, sidx)] = (cpu_buf, ev_h2d)

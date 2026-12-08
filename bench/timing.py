"""Steady-state iteration timing of ForgeWM's unmodified train.py via runpy.

Run under torchrun with the candidate/reference tree as working directory:

  torchrun --standalone --nnodes=1 --nproc-per-node=2 <bench>/timing.py --out <prefix> [options] -- \
      --config_path <timing.yaml> --logdir <dir> --no_save --no_visualize --disable-wandb

Every optimizer step of DiffusionTrainer.train() ends with one call to generator_optimizer.step(),
observed through PyTorch's global register_optimizer_step_post_hook without modifying any training code.

Window edges are bracketed by torch.cuda.synchronize(); nothing else synchronizes.
Each rank writes <prefix>.r<rank>.json; bench.py merges ranks by taking the slowest rank per window.
"""
import multiprocessing
try:
    multiprocessing.set_start_method('fork', force=True)
except RuntimeError:
    pass

import argparse
import json
import os
import runpy
import signal
import sys
import time
from pathlib import Path

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

T_START = time.perf_counter()


def compile_count():
    """Graphs torch.compile has compiled so far in this process (0 if dynamo was never imported)."""
    utils = sys.modules.get('torch._dynamo.utils')
    if utils is None:
        return 0
    return int(utils.counters['stats']['unique_graphs']) + int(utils.counters['aot_autograd']['total'])


class StopTiming(BaseException):
    """BaseException so `except Exception` blocks in training code cannot swallow it."""


def kill_descendants():
    """Kill worker subprocesses (DataLoader / compile workers) before os._exit."""
    children = {}
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        try:
            with open(f'/proc/{d}/stat') as f:
                ppid = int(f.read().rsplit(')', 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(ppid, []).append(int(d))
    stack, found = [os.getpid()], []
    while stack:
        for c in children.get(stack.pop(), []):
            found.append(c)
            stack.append(c)
    for pid in found:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    return len(found)


def _categorize_kernel(name):
    n = name.lower()
    if 'nccl' in n:
        return 'nccl'
    if 'flex' in n or 'flash' in n or 'fmha' in n or 'sdpa' in n:
        return 'attention'
    if any(k in n for k in ('gemm', 'cutlass', 'cublas', 'nvjet', 'sm90_xmma', 'wgrad', 'dgrad',
                            'fprop', 'cudnn', 'implicit_convolve', 'scudnn', 'convolve', 'xmma')):
        return 'gemm_conv'
    if 'memcpy' in n or 'memset' in n:
        return 'memcpy'
    if 'norm' in n or 'reduce' in n or 'softmax' in n or 'welford' in n:
        return 'norm_reduce'
    if 'triton' in n:
        return 'triton_other'
    return 'elementwise_other'


class StepTimer:
    def __init__(self, warmup, window, repeats, profile=None, profile_out=None):
        self.warmup = warmup
        self.window = window
        self.repeats = repeats
        self.profile = profile
        self.profile_out = profile_out
        self.marks = {warmup + k * window - 1: k for k in range(repeats + 1)}
        self.last = max(self.marks)
        self.it = -1
        self.edges = {}
        self.first_iter_s = None
        self.nvtx_open = False
        self.prof_ctx = None
        self.prof_summary = None
        self.rank = int(os.environ.get('RANK', '0'))

    def _open_nvtx(self):
        torch.cuda.nvtx.range_push(f'step {self.it + 1}')
        self.nvtx_open = True

    def __call__(self, _opt, _args, _kwargs):
        self.it += 1
        if self.nvtx_open:
            torch.cuda.nvtx.range_pop()
            self.nvtx_open = False
        if self.it == 0:
            torch.cuda.synchronize()
            self.first_iter_s = time.perf_counter() - T_START
        k = self.marks.get(self.it)
        if k is not None:
            torch.cuda.synchronize()
            self.edges[k] = (time.perf_counter(), time.time(), compile_count())
            if self.profile == 'nsys':
                if k == 0:
                    torch.cuda.cudart().cudaProfilerStart()
                else:
                    torch.cuda.cudart().cudaProfilerStop()
                    raise StopTiming()
            elif self.profile == 'torch' and self.rank == 0:
                if k == 0:
                    self.prof_ctx = torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CUDA],
                        record_shapes=False,
                    )
                    self.prof_ctx.__enter__()
                else:
                    if self.prof_ctx is not None:
                        self.prof_ctx.__exit__(None, None, None)
                        self._save_torch_profile()
                    raise StopTiming()
            if self.it == self.last:
                raise StopTiming()
        self._open_nvtx()

    def _save_torch_profile(self):
        cat_us, total_us, top = {}, 0.0, []
        for e in self.prof_ctx.key_averages():
            if e.device_type != torch.autograd.DeviceType.CUDA:
                continue
            cu = getattr(e, 'self_device_time_total', 0.0) or getattr(e, 'self_cuda_time_total', 0.0)
            if cu > 0:
                total_us += cu
                c = _categorize_kernel(e.key)
                cat_us[c] = cat_us.get(c, 0.0) + cu
                top.append({'cuda_ms': round(cu / 1000.0, 2), 'count': int(e.count),
                            'category': c, 'kernel': e.key[:160]})
        top.sort(key=lambda x: -x['cuda_ms'])
        self.prof_summary = {
            'total_cuda_ms': round(total_us / 1000.0, 2),
            'categories_ms': {k: round(v / 1000.0, 2) for k, v in sorted(cat_us.items(), key=lambda x: -x[1])},
            'categories_pct': {k: round(v / max(total_us, 1.0) * 100.0, 2)
                               for k, v in sorted(cat_us.items(), key=lambda x: -x[1])},
            'top30_kernels': top[:30],
        }
        if self.profile_out:
            Path(self.profile_out).write_text(json.dumps(self.prof_summary, indent=2) + '\n')

    def report(self):
        windows = []
        for k in range(self.repeats):
            if k not in self.edges or k + 1 not in self.edges:
                continue
            a, b = self.edges[k], self.edges[k + 1]
            windows.append({
                'k': k,
                'iterations': self.window,
                'seconds': b[0] - a[0],
                'wall_start': a[1],
                'wall_end': b[1],
                'compiles_in_window': b[2] - a[2],
            })
        return windows


def main():
    if '--' not in sys.argv:
        raise SystemExit('usage: timing.py [options] -- <train.py arguments>')
    split = sys.argv.index('--')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, help='output prefix; writes <prefix>.r<rank>.json')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--window', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--entry', default='train.py')
    parser.add_argument('--profile', choices=('torch', 'nsys'), default=None)
    parser.add_argument('--profile-iters', type=int, default=1)
    parser.add_argument('--profile-out', default=None)
    args = parser.parse_args(sys.argv[1:split])
    train_argv = sys.argv[split + 1:]

    window = args.profile_iters if args.profile else args.window
    repeats = 1 if args.profile else args.repeats
    timer = StepTimer(args.warmup, window, repeats, profile=args.profile, profile_out=args.profile_out)
    handle = register_optimizer_step_post_hook(timer)
    entry = Path(args.entry).resolve()
    sys.path.insert(0, str(entry.parent))
    sys.argv = [str(entry), *train_argv]
    rank = int(os.environ.get('RANK', '0'))
    status, error = 'incomplete', None
    try:
        runpy.run_path(str(entry), run_name='__main__')
    except StopTiming:
        status = 'ok'
    except BaseException as exc:
        status, error = 'error', f'{type(exc).__name__}: {exc}'
    finally:
        handle.remove()

    result = {
        'status': status,
        'error': error,
        'rank': rank,
        'world_size': int(os.environ.get('WORLD_SIZE', '1')),
        'warmup': args.warmup,
        'window': window,
        'repeats': repeats,
        'profile': args.profile,
        'iterations_seen': timer.it + 1,
        'startup_to_first_iteration_s': timer.first_iter_s,
        'peak_memory_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_memory_reserved_bytes': torch.cuda.max_memory_reserved(),
        'windows': timer.report() if status == 'ok' else [],
        'train_argv': train_argv,
        'math_flags_at_end': {
            'matmul.allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn.allow_tf32': torch.backends.cudnn.allow_tf32,
        },
    }
    Path(f'{args.out}.r{rank}.json').write_text(json.dumps(result, indent=1) + '\n')
    sys.stdout.flush()
    sys.stderr.flush()
    kill_descendants()
    os._exit(0 if status == 'ok' else 1)


if __name__ == '__main__':
    main()

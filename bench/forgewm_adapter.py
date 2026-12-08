"""numerics adapter for ForgeWM Stage-1 Causal Teacher-Forcing (trainer/diffusion.py).

build() constructs the candidate/reference tree's own DiffusionTrainer from the frozen config,
exactly as train.py main() does (with config.seed overridden to the case's non-zero seed so that
multi-seed trajectories sample distinct diffusion noise/timestep streams).

step() runs ONE real iteration of DiffusionTrainer.train() without patching upstream code:
- Feed wraps trainer.dataloader so that each call yields exactly 1 batch and raises StopIteration_
  on the next request, terminating train() cleanly after train_one_step finishes;
- instance-level wrappers around model.generator_loss and model.generator.clip_grad_norm_ capture
  the exact scalar loss, grad_norm, per-frame x0 MSE, and I2V conditioning statistics.
"""
import multiprocessing
try:
    multiprocessing.set_start_method('fork', force=True)
except RuntimeError:
    pass

import gc
import hashlib
import importlib
import json
import os
import random
from pathlib import Path
import sys

import numpy as np
import torch
import torch.distributed as dist

from numerics.adapter import Adapter, Objects

WRAPPER_PREFIXES = ('_fsdp_wrapped_module.', '_checkpoint_wrapped_module.', '_orig_mod.')
FLASH_FUNCS = (
    'flash_attn_varlen_func', 'flash_attn_func',
    'flash_attn_qkvpacked_func', 'flash_attn_kvpacked_func',
    'flash_attn_varlen_qkvpacked_func', 'flash_attn_varlen_kvpacked_func',
)


class StopIteration_(BaseException):
    """Terminates DiffusionTrainer.train() at the next batch request after 1 step completes."""


def _tensor_digest(t):
    if isinstance(t, torch.Tensor):
        b = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        return hashlib.sha256(b).hexdigest()[:16]
    return hashlib.sha256(repr(t).encode()).hexdigest()[:16]


def _batch_digest(batch):
    h = hashlib.sha256()
    if 'prompts' in batch:
        h.update(json.dumps(list(batch['prompts']), ensure_ascii=False).encode())
    for k in ('clean_latent', 'mouse_condition', 'keyboard_condition'):
        if k in batch:
            h.update(k.encode() + b':' + _tensor_digest(batch[k]).encode() + b'\n')
    return h.hexdigest()[:24]


class Feed:
    """Stands in for trainer.dataloader: passes through the trainer's deterministic loader,
    allows at most `allow` batches per step, and records exact content digests."""

    def __init__(self, it):
        self.it = it
        self.allow = 0
        self.digests = []
        self.shapes = {}

    def __iter__(self):
        return self

    def __next__(self):
        if self.allow <= 0:
            raise StopIteration_()
        self.allow -= 1
        batch = next(self.it)
        self.digests.append(_batch_digest(batch))
        self.shapes = {
            k: list(batch[k].shape)
            for k in ('clean_latent', 'mouse_condition', 'keyboard_condition')
            if k in batch and isinstance(batch[k], torch.Tensor)
        }
        return batch


def force_deterministic_flash_attn():
    for name in ('flash_attn', 'flash_attn.flash_attn_interface', 'flash_attn_interface'):
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        for fn in FLASH_FUNCS:
            f = getattr(mod, fn, None)
            if f is None or getattr(f, '_bench_deterministic', False):
                continue

            def wrapped(*args, _f=f, **kwargs):
                kwargs['deterministic'] = True
                return _f(*args, **kwargs)
            wrapped._bench_deterministic = True
            setattr(mod, fn, wrapped)


def isolate_third_party_random():
    """Keep Triton / Inductor cache-filename randomness out of Python's global random stream."""
    sys_rng = random.SystemRandom()
    for mod_name in ('triton.runtime.cache', 'torch._inductor.codecache'):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, 'random'):
            mod.random = sys_rng


_orig_init_process_group = dist.init_process_group


def _init_once(*args, **kwargs):
    if dist.is_initialized():
        return None
    return _orig_init_process_group(*args, **kwargs)


class ForgeWMAdapter(Adapter):
    name = 'forgewm_stage1_tf'

    def __init__(self, repo, config):
        self.repo = Path(repo).resolve()
        self.config_path = str(Path(config).resolve())
        self.trainer = None
        self.feed = None
        self._last = {}

    def build(self, seed, golden=False):
        if golden:
            raise SystemExit('ForgeWM Stage-1 trains under FSDP bf16 mixed precision; no fp64 golden record')
        self._release()
        os.chdir(self.repo)
        if str(self.repo) not in sys.path:
            sys.path.insert(0, str(self.repo))
        isolate_third_party_random()
        if torch.are_deterministic_algorithms_enabled():
            force_deterministic_flash_attn()
        dist.init_process_group = _init_once

        from omegaconf import OmegaConf
        from trainer import DiffusionTrainer

        config = OmegaConf.load(self.config_path)
        default_config = OmegaConf.load('configs/default.yaml')
        config = OmegaConf.merge(default_config, config)
        config.no_save = True
        config.no_visualize = True
        config.config_name = os.path.basename(self.config_path).split('.')[0]
        config.logdir = ''
        config.wandb_save_dir = ''
        config.disable_wandb = True
        # Ensure non-zero seed matches the case seed (upstream seed==0 draws a random seed!)
        config.seed = int(seed) if int(seed) != 0 else 42
        assert config.trainer == 'diffusion', config.trainer

        self.trainer = DiffusionTrainer(config)
        self.feed = Feed(self.trainer.dataloader)
        self.trainer.dataloader = self.feed
        self._trainable_params = [p for p in self.trainer.model.generator.parameters() if p.requires_grad]
        with torch.no_grad():
            self._init_params = [p.detach().float().clone() for p in self._trainable_params]
            self._prev_params = [p.detach().float().clone() for p in self._trainable_params]

    def _release(self):
        if self.trainer is not None:
            self._trainable_params = None
            self._init_params = None
            self._prev_params = None
            self.trainer = None
            self.feed = None
            gc.collect()
            torch.cuda.empty_cache()

    def objects(self):
        m = self.trainer.model
        return Objects(
            models={'generator': m.generator},
            optimizers={'generator': self.trainer.generator_optimizer},
            sync={'generator': 'local'},
            count_forwards=True,
        )

    def phases(self):
        return ['train']

    def set_phase(self, phase, step):
        pass

    def batch(self, step, rank):
        return None

    def step(self, step, batch):
        t = self.trainer
        self.feed.allow = 1
        self.feed.digests = []
        self.feed.shapes = {}

        captured = {'gen_loss_calls': 0, 'scalars': {}, 'shapes': {}}
        orig_gen_loss = t.model.generator_loss
        orig_clip_grad = t.model.generator.clip_grad_norm_

        def obs_gen_loss(*args, **kwargs):
            captured['gen_loss_calls'] += 1
            cond = kwargs.get('conditional_dict') or (args[1] if len(args) > 1 else {})
            if isinstance(cond, dict):
                if 'cond_concat' in cond and isinstance(cond['cond_concat'], torch.Tensor):
                    cc = cond['cond_concat'].detach().float()
                    captured['shapes']['cond_concat'] = list(cc.shape)
                    captured['scalars']['cond_concat_mean'] = cc.mean()
                    captured['scalars']['cond_concat_std'] = cc.std()
                if 'visual_context' in cond and isinstance(cond['visual_context'], torch.Tensor):
                    vc = cond['visual_context'].detach().float()
                    captured['shapes']['visual_context'] = list(vc.shape)
                    captured['scalars']['visual_context_mean'] = vc.mean()
                    captured['scalars']['visual_context_std'] = vc.std()
            loss, log_dict = orig_gen_loss(*args, **kwargs)
            captured['scalars']['generator_loss'] = loss.detach().float().reshape(())
            if isinstance(log_dict, dict) and 'x0' in log_dict and 'x0_pred' in log_dict:
                with torch.no_grad():
                    x0 = log_dict['x0'].detach().float()
                    x0_pred = log_dict['x0_pred'].detach().float()
                    sq = (x0 - x0_pred) ** 2
                    per_frame = sq.mean(dim=(0, 2, 3, 4))
                    captured['scalars']['x0_mse'] = sq.mean().reshape(())
                    captured['scalars']['x0_mse_frame0'] = per_frame[0].reshape(())
                    captured['scalars']['x0_mse_frame_mid'] = per_frame[len(per_frame) // 2].reshape(())
                    captured['scalars']['x0_mse_frame_last'] = per_frame[-1].reshape(())
            return loss, log_dict

        def obs_clip_grad(*args, **kwargs):
            gn = orig_clip_grad(*args, **kwargs)
            if isinstance(gn, torch.Tensor):
                captured['scalars']['generator_grad_norm'] = gn.detach().float().reshape(())
            else:
                captured['scalars']['generator_grad_norm'] = torch.tensor(float(gn))
            return gn

        t.model.generator_loss = obs_gen_loss
        t.model.generator.clip_grad_norm_ = obs_clip_grad
        try:
            t.train()
        except StopIteration_:
            pass
        finally:
            t.model.generator_loss = orig_gen_loss
            t.model.generator.clip_grad_norm_ = orig_clip_grad

        if self.feed.allow != 0:
            raise RuntimeError(f'step consumed {1 - self.feed.allow} batches, expected 1')
        if captured['gen_loss_calls'] != 1:
            raise RuntimeError(f'generator_loss called {captured["gen_loss_calls"]} times, expected 1')

        with torch.no_grad():
            d_init_sq = torch.zeros((), device=t.device, dtype=torch.float64)
            d_step_sq = torch.zeros((), device=t.device, dtype=torch.float64)
            for p, p0, pp in zip(self._trainable_params, self._init_params, self._prev_params):
                pf = p.detach().float()
                d_init_sq += (pf - p0).double().pow(2).sum()
                d_step_sq += (pf - pp).double().pow(2).sum()
                pp.copy_(pf)
            if dist.is_initialized():
                dist.all_reduce(d_init_sq, op=dist.ReduceOp.SUM)
                dist.all_reduce(d_step_sq, op=dist.ReduceOp.SUM)
            captured['scalars']['param_disp_l2'] = d_init_sq.sqrt().float().reshape(())
            captured['scalars']['step_disp_l2'] = d_step_sq.sqrt().float().reshape(())

        self._last = {
            'batch_digest': ','.join(self.feed.digests),
            'batch_shapes': json.dumps(self.feed.shapes, sort_keys=True),
            'cond_shapes': json.dumps(captured['shapes'], sort_keys=True),
            'gen_loss_calls': captured['gen_loss_calls'],
        }
        return captured['scalars']

    def invariants(self):
        t = self.trainer
        return {
            'trainer.step': int(t.step),
            'max_grad_norm': float(t.max_grad_norm),
            'gen_loss_calls': self._last.get('gen_loss_calls'),
            'batch_digest': self._last.get('batch_digest', ''),
            'batch_shapes': self._last.get('batch_shapes', ''),
            'cond_shapes': self._last.get('cond_shapes', ''),
        }

    def canonical(self, kind, name, tensor):
        for p in WRAPPER_PREFIXES:
            name = name.replace(p, '')
        return {name: tensor}

    def save_state(self, path):
        raise NotImplementedError('cases start cleanly from the frozen MG2-base config')

    def load_state(self, path):
        raise NotImplementedError('cases start cleanly from the frozen MG2-base config')

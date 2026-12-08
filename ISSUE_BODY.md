### Upstream repository

https://github.com/asdfo123/ForgeWM @ a922c6b42d2e1dcfdc367a27a07c0148cb8ed6d8

### Domain

Video Generation

### Other domain

_No response_

### Workload

ForgeWM Stage-1 causal teacher-forcing (Wan2.1-1.3B I2V + 30-block ActionModule, FSDP, 81-frame 352×640)

### Optimized repository

https://github.com/asdfo123/Faster-ForgeWM

### Judged commit

3e6f6e8794c6033b8cfc12b48d1767a2f896ab9a

### Speedup

10.3734 → 5.1625 s/iter (2.01×, exact 2.0094×), steady-state optimizer iteration time on 2 × NVIDIA H20 (official A-B-A `check --final`: `ref_a = 10.3439 s`, `cand = 5.1625 s`, `ref_b = 10.4029 s`, `ref_spread = 0.57%`; startup to first timed iteration also reduced `231.5 → 86.2 s`).

- `evaluator_sha256`: `e844d01dedecaeaeff47039ec279bf57465e529eaa827fed40d8f6e160b010b4`
- `source_digest`: `6d3303c44e6d1d0b2358caf583f9732735a220b130c0017b848fc5270ccd45e0`

### Hardware

2 × NVIDIA H20 (Hopper SM90, 96 GB HBM3, NVLink, same NUMA node) for the official frozen 4-gate A-B-A judge; 4 × NVIDIA H20 for the 40-step end-to-end validation. PyTorch 2.9.1, CUDA 12.9, Triton 3.4.0, FlashAttention-3 (`flash_attn_interface`).

### End-to-end validation

- **Frozen 4-gate judge (`results/final_official/check.json`)**: **PASS (Tier N1)**. Gate 0 AST/config integrity PASS (`46/46` frozen inputs matched); Gate 2 `17,084` tensors checked (`0` errors, `0` exact failures, `0` dtype changes); Gate 3 (30-step paired deterministic trajectory on seed `1001`, `k = 3.0` vs 6-seed frozen reference `bench/traj/frozen.json`) `verdict = equivalent` with all 7 endpoints within `0.06σ–0.62σ` (`param_disp_step0 = -0.065σ`, `generator_loss = +0.268σ`, `generator_grad_norm = +0.568σ`, `x0_mse = +0.313σ`, `x0_mse_frame0 = +0.621σ`, `x0_mse_frame_last = +0.274σ`, `param_disp_l2 = -0.471σ`).
- **Trajectory calibration (`task/traj_loo.json`)**: 6-seed leave-one-out (`k = 3.0`) passed with `0/7` rejections on legitimate `AdamW(fused=True)` variant (`0.33σ–0.43σ`) and `0/7` passes on `+2%` learning-rate control arm (`8.75σ–13.22σ`).
- **Default-off parity (`results/default_off_check.json`)**: All `FORGEWM_OPT_*` unset passes as **Tier N0** (`17,084 / 17,084` bitwise identical).
- **4 × H20 40-step E2E training (`results/e2e_4xh20/summary.json`, `docs/e2e_validation.md`)**: Steady-state step time `10.458 → 5.100 s/iter` (**2.05×**), total 40-step wall-clock including 2× FSDP checkpoint saves `672.3 → 418.3 s` (**1.61×**). Loss curve Pearson `r = 0.999884` (`mean |Δloss| = 0.000569`, `max |Δloss| = 0.001600`), `x0_mse` Pearson `r = 0.999956`. Step-40 checkpoint strictly reloads into unmodified upstream (`1,399 / 1,399` tensors matched, `0` non-finite values, `rel L2 = 0.002591`, global update cosine `0.6766`).

### Agent and model

Antigravity + Gemini (ResearchBoost-Agent 9-round frozen-judge campaign)

### How to reproduce

```bash
# 1. Verify frozen judge manifest (CPU only)
sha256sum -c judge.sha256

# 2. Export Matrix-Game-2.0 weights and Action LMDB dataset paths
export FORGE_ASSETS=/path/to/models
export FORGE_DATA=/path/to/action_lmdb

# 3. Baseline training (all FORGEWM_OPT_* unset)
torchrun --nproc-per-node=4 train.py \
  --config_path configs/stage1_teacher_forcing.yaml \
  --logdir outputs/ref --no_visualize --disable-wandb

# 4. Optimized training (switches from configs/faster_forgewm_switches.json)
eval "$(python3 -c 'import json; d=json.load(open("configs/faster_forgewm_switches.json"))["environment"]; print("\n".join(f"export {k}={v}" for k,v in d.items()))')"
torchrun --nproc-per-node=4 train.py \
  --config_path configs/stage1_teacher_forcing.yaml \
  --logdir outputs/opt --no_visualize --disable-wandb

# 5. Frozen 2-GPU judge check
CUDA_VISIBLE_DEVICES=0,1 python3 bench/bench.py check \
  --tree . --out runs/repro_check --config configs/faster_forgewm_switches.json
```

### Checklist

- [x] I ran the optimization with ResearchBoost-Agent (the Quick start or a task in this repository).
- [x] The judge was frozen before optimization started, and its hash did not change.
- [x] The optimized repository is public and reproduces the numbers above.
- [x] I agree to have this result listed in the README, linking to my repository.

### ResearchBoost-Bench

- [x] Consider this case for ResearchBoost-Bench.

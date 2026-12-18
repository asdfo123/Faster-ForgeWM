# Measurement & Verification Methodology

This document records the frozen judge specification, calibration results, and official A-B-A verification evidence for **Faster-ForgeWM** (`3e6f6e8794c6033b8cfc12b48d1767a2f896ab9a`).

---

## 1. Frozen Workload & Judge Identity

- **Task**: ForgeWM Stage-1 Causal Teacher-Forcing (`configs/stage1_teacher_forcing.yaml`, Wan2.1-1.3B I2V + 30-block `ActionModule`, `FSDP` full-shard, BF16 mixed precision with FP32 master weights and AdamW `lr=2e-5, beta1=0.0, beta2=0.999`, 81-frame `352×640` video / `[1, 21, 16, 44, 80]` latents, `num_frame_per_block=3`, `batch_size=1` per GPU).
- **Upstream reference commit**: `a922c6b42d2e1dcfdc367a27a07c0148cb8ed6d8` (`asdfo123/ForgeWM`)
- **Judged candidate commit**: `3e6f6e8794c6033b8cfc12b48d1767a2f896ab9a`
- **Hardware**: 2× NVIDIA H20 (Hopper SM90, 96 GB HBM3, NVLink, same NUMA node); PyTorch `2.9.1`, CUDA `12.9`, Triton `3.4.0`, FlashAttention-3 (`flash_attn_interface`).
- **Frozen judge manifest**: [`judge.sha256`](../judge.sha256) (22 files across `numerics/` and `bench/`).
- **`evaluator_sha256`**: `e844d01dedecaeaeff47039ec279bf57465e529eaa827fed40d8f6e160b010b4` (matches [`task/formulation.json`](../task/formulation.json) and [`results/final_official/check.json`](../results/final_official/check.json)).
- **`source_digest`**: `6d3303c44e6d1d0b2358caf583f9732735a220b130c0017b848fc5270ccd45e0` (reproduced directly from git tree `3e6f6e8794c6033b8cfc12b48d1767a2f896ab9a`).

---

## 2. Four-Gate Judge Structure

Defined in [`bench/bench.py`](../bench/bench.py) and frozen prior to optimization:

1. **Gate 0 (Structure & Frozen Inputs)**:
   - Verifies `train.py` AST, `DiffusionTrainer.train()` outer-loop AST, and `configs/stage1_teacher_forcing.yaml` / `configs/default.yaml` bytes match upstream `a922c6b`.
   - Verifies all 46 frozen inputs (configs, model weights, LMDB shards) before and after every check (`inputs_after.ok = true`, `46/46 match`).
2. **Gate 1 (Steady-State Timing & Benefit)**:
   - Runs `torchrun --nproc-per-node=2 bench/timing.py` with `5` warmup iterations followed by `2 × 10 = 20` timed steady-state optimizer steps (max rank time per window, zero graph recompiles inside timed windows).
   - For `check --final`, executes a live **A-B-A** sequence (`ref_a → cand → ref_b`) on the same two GPUs, requiring `ref_spread <= 5%` and `speedup > max(1.02, 1 + 2 * ref_spread)`.
3. **Gate 2 (2-Step Deterministic Invariants)**:
   - Records `17,084` tensors (activations, gradients, losses, parameter displacements, optimizer states) over 2 deterministic steps (`--deterministic`, CountSketch dim 4096) and compares against frozen reference records (`bench/records/ref/`).
   - Requires `0` errors, `0` exact failures, `0` parameter/optimizer dtype changes, and `0` precision mode changes. Bitwise identity on all `17,084` tensors passes directly as **Tier N0**.
4. **Gate 3 (30-Step Paired Statistical Trajectory — Tier N1)**:
   - When Gate 2 is not bitwise identical, runs a 30-step deterministic trajectory on the first frozen reference seed (`1001`) and evaluates 7 endpoints (`param_disp_step0` at step 0, and `generator_loss`, `generator_grad_norm`, `x0_mse`, `x0_mse_frame0`, `x0_mse_frame_last`, `param_disp_l2` averaged over steps 15–30) against the 6-seed frozen reference standard deviation `σ_seed` (`bench/traj/frozen.json`, seeds `1001–1006`).
   - Requires every endpoint to lie within `±3.0 σ_seed` (`verdict = equivalent`).

---

## 3. Trajectory Calibration (Leave-One-Out)

Before optimization began, the 6-seed trajectory gate was calibrated with `numerics traj-loo` (`k = 3.0`, gate seed `1001`) against a legitimate numerical variant (`AdamW(fused=True)`) and a subtle defect control (`+2%` learning rate), recorded in [`task/traj_loo.json`](../task/traj_loo.json):

| Calibration Arm | Recording Path | Expected Verdict | LOO Judgments (7 folds) | Worst `\|z\|` across folds | Result |
|---|---|---|---|---:|---|
| Legitimate variant (`AdamW fused=True`) | [`results/calibration/traj_var_fused_adam/`](../results/calibration/traj_var_fused_adam/) | `equivalent` | `0 / 7` rejections | `0.33σ – 0.43σ` (`generator_grad_norm`) | **PASS** |
| Control defect (`lr × 1.02`) | [`results/calibration/traj_ctrl_lr102/`](../results/calibration/traj_ctrl_lr102/) | `different` | `0 / 7` passes | `8.75σ – 13.22σ` (`param_disp_step0`) | **PASS** |

---

## 4. Official Final A-B-A Check Results

Recorded in [`results/final_official/check.json`](../results/final_official/check.json) (`final: true`, `status: "PASS"`, `tier: "N1"`):

### Gate 1: A-B-A Timing (2× H20)

| Arm | Window 0 (10 iters) | Window 1 (10 iters) | Window Spread | `s/iter` | Startup to 1st Iter | Peak Alloc / Res |
|---|---:|---:|---:|---:|---:|---:|
| `ref_a` (upstream `a922c6b`) | `103.256 s` | `103.621 s` | `0.35%` | `10.3439 s` | `232.6 s` | `25.35 / 34.33 GiB` |
| **`cand` (`3e6f6e8` + switches)** | **`51.635 s`** | **`51.615 s`** | **`0.04%`** | **`5.1625 s`** | **`86.2 s`** | **`74.17 / 86.32 GiB`** |
| `ref_b` (upstream `a922c6b`) | `103.995 s` | `104.063 s` | `0.07%` | `10.4029 s` | `230.3 s` | `25.35 / 34.38 GiB` |

- **Reference mean**: `10.3734 s/iter` (`ref_spread = 0.57%`, well within `5.0%` `pair_band`; frozen 3-run baseline in [`task/timing_ref.json`](../task/timing_ref.json) was `10.4135 s/iter`, spread `0.13%`).
- **Official A-B-A speedup**: **`2.009375×` (`2.01×`)**, clearing the `1.02×` benefit bar by `>50×`.

### Gate 2 & Default-Off Verification

- **Optimized switches enabled**: `status = INCORRECT` (`checked = 17,084`, `bitwise_identical = 6,422`, `violations = 10,662` over threshold, `errors = 0`, `exact_failures = 0`, `dtype_changes = 0`, `precision_mode_changes = 0`), so correctness is adjudicated by Gate 3 (**Tier N1**).
- **Default-off (`FORGEWM_OPT_*` unset, [`results/default_off_check.json`](../results/default_off_check.json))**: **`PASS (Tier N0)`**, **`17,084 / 17,084` tensors bitwise identical** (`0` violations).

### Gate 3: 30-Step Paired Trajectory (`results/final_official/trajectory/traj_report.json`)

Seed `1001`, `k = 3.0`, verdict = **`equivalent`**:

| Endpoint | Steps | Candidate − Ref (`mean`) | Frozen `σ_seed` | `±3σ` Bound | Standardized `mean / σ` | State |
|---|---|---:|---:|---:|---:|---|
| `param_disp_step0` | `[0, 1)` | `-0.000107` | `0.001646` | `0.004939` | **`-0.065σ`** | `within` |
| `generator_loss` | `[15, 30)` | `+0.001111` | `0.004151` | `0.012452` | **`+0.268σ`** | `within` |
| `generator_grad_norm` | `[15, 30)` | `+0.028606` | `0.050353` | `0.151059` | **`+0.568σ`** | `within` |
| `x0_mse` | `[15, 30)` | `+0.000870` | `0.002776` | `0.008329` | **`+0.313σ`** | `within` |
| `x0_mse_frame0` | `[15, 30)` | `+0.000043` | `0.000070` | `0.000209` | **`+0.621σ`** | `within` |
| `x0_mse_frame_last` | `[15, 30)` | `+0.003143` | `0.011489` | `0.034467` | **`+0.274σ`** | `within` |
| `param_disp_l2` | `[15, 30)` | `-0.034266` | `0.072724` | `0.218172` | **`-0.471σ`** | `within` |

Maximum absolute standardized deviation across all 7 endpoints is **`0.621σ`** (`4.8×` inside the `3.0σ` threshold).

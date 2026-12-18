# Faster-ForgeWM

Accelerated **ForgeWM Stage-1 Causal Teacher-Forcing** training (`Wan2.1-1.3B` I2V + 30-block `ActionModule`, FSDP full-shard, 81-frame 352×640 video latents), optimized with [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent) against a frozen 4-gate judge.

- **Upstream baseline**: [`asdfo123/ForgeWM`](https://github.com/asdfo123/ForgeWM) @ [`a922c6b`](https://github.com/asdfo123/ForgeWM/commit/a922c6b42d2e1dcfdc367a27a07c0148cb8ed6d8) (`configs/stage1_teacher_forcing.yaml`)
- **Judged candidate commit**: `3e6f6e8794c6033b8cfc12b48d1767a2f896ab9a`
- **Official A-B-A speedup (2× NVIDIA H20, 96 GB)**: **`2.01×`** (`10.3734 → 5.1625 s/iter`, exact **`2.0094×`**, `ref_a = 10.3439 s`, `ref_b = 10.4029 s`, spread `0.57%`)
- **4× NVIDIA H20 E2E validation (40 steps + checkpoint save/reload)**: **`2.05×`** steady-state step time (`10.458 → 5.100 s/iter`), **`1.61×`** total wall-clock (`672.3 → 418.3 s`), loss curve Pearson `r = 0.999884`, `1,399/1,399` parameter tensors strictly reloaded (`rel L2 = 0.259%`, global update cosine = `0.6766`)
- **Correctness**: **PASS (`Tier N1`)** on the frozen 4-gate judge — Gate 0 AST/config intact; **Gate 2 reported `INCORRECT` (`10,662 / 17,084` tensors over threshold, `6,422` bitwise identical, `0` errors, `0` exact failures, `0` dtype changes)**, so acceptance passes via **Gate 3 (`Tier N1`)**: 30-step paired trajectory `verdict = equivalent` with all 7 endpoints within `0.62σ` (`0.06σ–0.62σ` vs `±3.0σ` bound). With all `FORGEWM_OPT_*` switches unset, the recorded Gate 2 run is **bitwise identical (`Tier N0`, `17,084/17,084`)** to upstream.

> **Important — Memory Trade-off & Determinism Caveats**
> - **GPU VRAM (`>80 GB` required for shipped switches):** Disabling all gradient checkpointing (`GRAD_CKPT_BLOCKS=0`) raises peak reserved VRAM from `34.36 GiB` (reference) to **`~86–89 GiB`** (`86.32 GiB` on 2× H20; `~89 GiB` in independent 2× L20X verification). **This configuration will not fit on 80 GB GPUs** (e.g., A100/H100 80 GB) without re-enabling gradient checkpointing (e.g., raising `FORGEWM_OPT_GRAD_CKPT_*`) or offloading more blocks.
> - **Host RAM (pinned):** Async CPU activation offload (`FORGEWM_OPT_CPU_ACT_OFFLOAD_BLOCKS=24`, `CAP_MB=2000`) uses up to **`~47 GiB` of pinned host RAM per rank** (e.g., up to `~94 GiB` on 2 GPUs, `~188 GiB` on 4 GPUs).
> - **Numerical equivalence & determinism:** Because Gate 2 is `INCORRECT` (`10,662` tensors over threshold from TF32/BF16 reduction-order differences in FA3 and fused kernels), correctness is established statistically at **Tier N1** (Gate 3), not bitwise identity. Individual fused Triton kernels avoid atomics, but **full candidate runs are not strictly deterministic** and can vary slightly across identical deterministic reruns (in independent 2× L20X 20-step checks by reviewers, `cand vs ref` update cosine `0.809 / 0.822` fell within the `ref vs ref` `0.747 / 0.832` and `cand vs cand` `0.823 / 0.798` noise floor).

---

## Verified Summary

| Metric | Upstream (`a922c6b`) | Faster-ForgeWM (`3e6f6e8`) | Delta / Ratio |
|---|---:|---:|---:|
| Steady-state step time (2× H20, official A-B-A) | `10.3734 s/iter` | **`5.1625 s/iter`** | **`2.0094×`** (`-50.2%`) |
| Startup to first timed iteration (2× H20) | `231.5 s` (avg) | **`86.2 s`** | **`2.69×` faster** |
| Peak GPU memory alloc / reserved (2× H20) | `25.35 / 34.36 GiB` | **`74.17 / 86.32 GiB`** (`~89 GiB` on L20X) | **`>80 GB` GPU required** (won't fit 80 GB GPUs) |
| Pinned host RAM for CPU offload (per rank) | `0 GiB` | **Up to `~47 GiB`** | `24 × 2000 MB` offload cap (`CPU_ACT_OFFLOAD=1`) |
| Steady-state step time (4× H20 E2E, 40 steps) | `10.458 s/iter` | **`5.100 s/iter`** | **`2.0507×`** (`-51.2%`) |
| Total 40-step wall-clock incl. 2× ckpt save (4× H20) | `672.3 s` | **`418.3 s`** | **`1.6073×`** (`-37.8%`) |
| Step-40 checkpoint parity (4× H20 E2E, `1,399` tensors) | Reference | `rel L2 = 0.259%`, `update cos = 0.6766` | Strict reload PASS (`0` NaN/Inf) |
| Gate 2 (2-step tensor comparison, `17,084` tensors) | Reference | `6,422` bitwise / `10,662` over threshold | `INCORRECT` (`0` exact/dtype fails → Gate 3) |
| Frozen Gate 3 trajectory (30 steps, 7 endpoints) | Reference (`±3.0σ`) | **`0.06σ – 0.62σ`** | **PASS (`N1`, `equivalent`)** |
| Default-off parity (`FORGEWM_OPT_*` unset) | Reference | **`17,084 / 17,084`** | **PASS (`N0`, bitwise)** |

**Frozen judge & audit records**:
- `evaluator_sha256`: `e844d01dedecaeaeff47039ec279bf57465e529eaa827fed40d8f6e160b010b4` ([`judge.sha256`](judge.sha256), [`task/formulation.json`](task/formulation.json))
- `source_digest`: `6d3303c44e6d1d0b2358caf583f9732735a220b130c0017b848fc5270ccd45e0` (judged commit `3e6f6e8794c6033b8cfc12b48d1767a2f896ab9a`)
- Official final A-B-A check: [`results/final_official/check.json`](results/final_official/check.json) & [`results/final_official/trajectory/traj_report.json`](results/final_official/trajectory/traj_report.json)
- Detailed measurement & calibration report: [`docs/measurement.md`](docs/measurement.md)
- 4× H20 E2E validation report: [`docs/e2e_validation.md`](docs/e2e_validation.md)
- Full 9-round engineering log: [`WORK_LOG.md`](WORK_LOG.md)

---

## Optimization Progression (9 Rounds)

All screening timings below compare against the frozen 3-run reference baseline (`10.4135 s/iter`, `task/timing_ref.json`); the official final A-B-A check (`results/final_official/check.json`) brackets candidate timing between two live reference runs (`ref_a = 10.3439 s`, `ref_b = 10.4029 s`, mean `10.3734 s/iter`).

| Round | Commit | Key Optimization | `s/iter` | Speedup | Peak Alloc / Res (GiB) | Status |
|---|---|---|---:|---:|---:|---|
| Baseline | `a922c6b` | Frozen upstream reference (`task/timing_ref.json`) | `10.4135` | `1.000×` | `25.35 / 34.38` | Ref |
| Round 1 | `cb08937` | Exact causal VAE zero-padded prefix cache (`FORGEWM_OPT_VAE_PREFIX_CACHE=1`) | `9.2537` | `1.125×` | `39.84 / 64.21` | Full Check PASS (`N0`) |
| Round 2 | `934a29f` | Streaming VAE calibration + selective Action+FFN grad checkpointing (`6` whole / `24` Action+FFN) | `8.3894` | `1.241×` | `79.13 / 83.11` | Full Check PASS (`N0`) |
| Round 3 | `984dd6b` | L0 runtime (`gc.disable`, skip sync/`empty_cache`, `pin_memory`, `FSDP forward_prefetch`) | `8.3001` | `1.255×` | `79.21 / 85.67` | Full Check PASS (`N0`) |
| Round 4 | `2e51ac6` | SM90 FlashAttention-3 Cross-Attn + exact block-causal FA3 Teacher-Forcing Self-Attn | `7.6845` | `1.355×` | `79.20 / 85.87` | Quick Check PASS (`N1`) |
| Round 5 | `bfea182` | Batched `ActionModule` (`B=2`) + algebraic `mouse_mlp` split + fused Triton mouse/keyboard attn | `6.8743` | `1.515×` | `79.10 / 85.88` | Quick Check PASS (`N1`) |
| Round 6 | `bff2970` | Fused Triton DiT ops (`RMSNorm+3D RoPE`, `AdaLN`, `GatedResidual`) + Fused AdamW + `0` whole-block ckpt | `6.0003` | `1.736×` | `76.54 / 84.34` | Quick Check PASS (`N1`) |
| Round 7 | `41b4621` | Memory-saving fused FFN GELU+Linear + async pinned CPU activation offload (**0 grad ckpt**) | `5.4476` | `1.912×` | `63.04 / 79.97` | Quick Check PASS (`N1`) |
| Round 8 | `f8c8e0f` | Algebraic per-conv frame-exact `channels_last_3d` VAE encode + 2D-collapsed 1f decode + BF16-matched NDHWC `RMS_norm+SiLU` | `5.2384` | `1.988×` | `63.45 / 80.25` | Quick Check PASS (`N1`) |
| Round 9 | `3e6f6e8` | Tiled `M=64` kbd attn + swizzled mouse attn + `N_SUB=20/16` AdaLN/GatedRes + fast GELU bwd + fused LayerNorm | `5.1617` | `2.018×` | `78.04 / 91.02` | Quick Check PASS (`N1`) |
| **Final A-B-A** | **`3e6f6e8`** | **All switches (`CPU_OFFLOAD_BLOCKS=24, CAP_MB=2000`), live A-B-A vs `10.3734 s/iter`** | **`5.1625`** | **`2.009×`** | **`74.17 / 86.32`** | **Official 4-Gate PASS (`N1`)** |

---

## Optimization Switches

All optimizations are strictly opt-in via environment variables (listed in [`configs/faster_forgewm_switches.json`](configs/faster_forgewm_switches.json)). Leaving all variables unset reverts bit-for-bit to upstream behavior (`Tier N0`, verified in [`results/default_off_check.json`](results/default_off_check.json)).

| Environment Variable | Value | Role |
|---|---:|---|
| `FORGEWM_OPT_VAE_PREFIX_CACHE` | `1` | Causal zero-padded I2V VAE encode prefix caching (`wan/modules/vae.py`) |
| `FORGEWM_OPT_VAE_FAST_CONV` | `1` | Frame-exact `channels_last_3d` VAE encode, 2D-collapsed 1f decode, fused NDHWC `RMS_norm+SiLU` (`wan/modules/vae_fast.py`) |
| `FORGEWM_OPT_L0_RUNTIME` | `1` | `gc.disable()`, skip non-log host sync/`empty_cache`, pinned `DataLoader`, FSDP `forward_prefetch` |
| `FORGEWM_OPT_FUSED_ADAMW` | `1` | PyTorch fused multi-tensor `AdamW(fused=True)` |
| `FORGEWM_OPT_FA3_CROSS_ATTN` | `1` | SM90 FlashAttention-3 dense cross-attention (`wan/modules/attention.py`) |
| `FORGEWM_OPT_FA3_TF_SELF_ATTN` | `1` | Exact block-causal FA3 Teacher-Forcing self-attention with global `(O, LSE)` backward (`wan/modules/fa3_tf_attn.py`) |
| `FORGEWM_OPT_ACTION_OPT` | `1` | Batched `ActionModule`, algebraic `mouse_mlp` split, fused Triton mouse/keyboard attention (`wan/modules/action_fused.py`) |
| `FORGEWM_OPT_FUSED_DIT_OPS` | `1` | Cached 3D RoPE + fused Triton `RMSNorm+RoPE`, `AdaLN`, `GatedResidual` (`wan/modules/dit_fused.py`) |
| `FORGEWM_OPT_FUSED_FFN_GELU` | `1` | Recompute-on-backward fused FFN GELU+Linear (`-19.9 GiB` saved activations across 30 blocks) |
| `FORGEWM_OPT_KERNEL_TUNING` | `1` | Tiled `M=64` kbd attn, swizzled mouse attn, high-CTA AdaLN/GatedRes bwd, fused `LayerNorm` |
| `FORGEWM_OPT_GRAD_CKPT_BLOCKS` / `_FFN_BLOCKS` / `_ACTION_BLOCKS` | `0` / `0` / `0` | Disables all gradient checkpointing recomputation |
| `FORGEWM_OPT_CPU_ACT_OFFLOAD` / `_BLOCKS` / `_CAP_MB` | `1` / `24` / `2000` | Async PCIe pinned-memory activation offload with 1-block-ahead backward prefetch (`wan/modules/cpu_offload.py`) |
| `PYTORCH_ALLOC_CONF` | `expandable_segments:True` | Reduces CUDA allocator fragmentation |

---

## How to Reproduce

### 1. Prerequisites & Assets

Follow upstream [ForgeWM](https://github.com/asdfo123/ForgeWM) to install dependencies (PyTorch 2.9+, CUDA 12.x, Triton 3.4+, FlashAttention-3 SM90 `flash_attn_interface` on Hopper GPUs) and download the Matrix-Game-2.0 base weights and pre-encoded Action LMDB dataset:

```bash
export FORGE_ASSETS=/path/to/models          # contains Matrix-Game-2.0/
export FORGE_DATA=/path/to/action_lmdb       # contains shard00..shard09/
```

### 2. Run Optimized Training Directly

```bash
# Baseline (all FORGEWM_OPT_* unset)
torchrun --nproc-per-node=4 train.py \
  --config_path configs/stage1_teacher_forcing.yaml \
  --logdir outputs/ref --no_visualize --disable-wandb

# Optimized (export variables from configs/faster_forgewm_switches.json)
eval "$(python3 -c 'import json; d=json.load(open("configs/faster_forgewm_switches.json"))["environment"]; print("\n".join(f"export {k}={v}" for k,v in d.items()))')"
torchrun --nproc-per-node=4 train.py \
  --config_path configs/stage1_teacher_forcing.yaml \
  --logdir outputs/opt --no_visualize --disable-wandb
```

### 3. Run the Frozen 4-Gate Judge

> **Why `bench/bench.json` is kept byte-frozen:** `bench/bench.json` is hashed into [`judge.sha256`](judge.sha256) and `evaluator_sha256` (and `bench/bench.py` hashes every `.py`/`.json`/`.yaml` file inside `bench/` outside `ref/`). To preserve automated `verify_case.py` `8/8 PASS` verification against the submitted evidence, `bench/bench.json` is left untouched and a portable template without machine-specific paths is provided at [`configs/bench.example.json`](configs/bench.example.json).

To reproduce the 2-GPU judge on another machine:

1. **Check out the frozen upstream reference** at `targets/forgewm/reference`:
   ```bash
   git clone https://github.com/asdfo123/ForgeWM targets/forgewm/reference
   git -C targets/forgewm/reference checkout a922c6b42d2e1dcfdc367a27a07c0148cb8ed6d8
   ```
2. **Verify committed judge hashes (CPU only, before modifying local files):**
   ```bash
   sha256sum -c judge.sha256
   ```
3. **Create a local `bench/bench.json` from the portable template** (in a local working copy — `bench/bench.py` resolves `torchrun` as `Path(python).parent / "torchrun"`):
   ```bash
   cp configs/bench.example.json bench/bench.json
   python3 -c 'import json, sys; p="bench/bench.json"; d=json.load(open(p)); d["python"]=sys.executable; json.dump(d, open(p,"w"), indent=2)'
   ```
4. **Re-freeze local input fingerprints (`freeze-inputs`):** Because [`task/formulation.json`](task/formulation.json) pins files larger than `400 MiB` by `size:mtime_ns`, another machine's copied weights/LMDB shards will differ in `mtime_ns` (and editing `bench/bench.json` changes `evaluator_sha256`). Run:
   ```bash
   python3 bench/bench.py freeze-inputs
   ```
   *(Note: this overwrites `task/formulation.json` and `judge.sha256` for your local rerun; do not commit those overwritten files over the original audit manifest. Also note that `bench/records/ref/` commits the frozen JSON manifests only; full Gate 2 reruns require generating the companion binary `.pt` sketch payloads once via `numerics record`.)*
5. **Run timing, standard check, or final A-B-A check:**
   ```bash
   # Timing-only or standard check
   CUDA_VISIBLE_DEVICES=0,1 python3 bench/bench.py time \
     --tree . --out runs/repro_time --config configs/faster_forgewm_switches.json

   CUDA_VISIBLE_DEVICES=0,1 python3 bench/bench.py check \
     --tree . --out runs/repro_check --config configs/faster_forgewm_switches.json

   # Final live A-B-A check (--final is intentionally refused unless task/final-evaluation exists)
   touch task/final-evaluation
   CUDA_VISIBLE_DEVICES=0,1 python3 bench/bench.py check --final \
     --tree . --out runs/repro_final --config configs/faster_forgewm_switches.json
   rm -f task/final-evaluation
   ```

### 4. Automated Case Verification (CPU Only)

Verify all committed evidence with ResearchBoost-Agent's `scripts/verify_case.py`:

```bash
python3 scripts/verify_case.py \
  --repo /path/to/Faster-ForgeWM \
  --commit 3e6f6e8794c6033b8cfc12b48d1767a2f896ab9a \
  --issue-body ISSUE_BODY.md
```

---

## Repository Layout

- `wan/modules/`, `trainer/`, `utils/`: Optimized ForgeWM source tree (judged commit `3e6f6e8794c6033b8cfc12b48d1767a2f896ab9a` is preserved verbatim in git history; subsequent commits on `main` contain only evidence, documentation, and comment wording updates).
- `configs/faster_forgewm_switches.json`: Exact switch configuration used for the official `check --final` and 4× H20 E2E runs.
- `configs/bench.example.json`: Portable `bench.json` template (kept outside `bench/` so `evaluator_sha256` and `judge.sha256` remain unchanged).
- `judge.sha256`, `numerics/`, `bench/`, `task/`: Frozen 4-gate judge, manifest, formulation hashes, timing reference, and leave-one-out calibration report.
- `results/final_official/`: Official A-B-A `check.json`, Gate 3 trajectory recordings, and `traj_report.json`.
- `results/calibration/`: Legitimate variant (`traj_var_fused_adam`) and control arm (`traj_ctrl_lr102`) trajectory recordings.
- `results/default_off_check.json`: Default-off `Tier N0` bitwise verification record.
- `results/e2e_4xh20/summary.json`: 4× H20 40-step end-to-end validation metrics.
- `docs/measurement.md`, `docs/e2e_validation.md`, `WORK_LOG.md`, `ISSUE_BODY.md`: Full audit documentation and RBA case submission draft.

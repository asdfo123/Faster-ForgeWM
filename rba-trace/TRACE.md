# `forgewm-stage1-tf` — ResearchBoost-Agent Optimization Trace

*Exported with `goal/export_case_trace.sh` (`schema: rba-trace@1`). Host paths, private IPs, and API tokens/credentials have been automatically stripped.*

## Run Summary

| Field | Value |
|---|---|
| **Task** | `forgewm-stage1-tf` |
| **Agent engine(s)** | `agy` |
| **Model(s)** | `gemini-4-neon-xhigh` |
| **Final check verdict** | `PASS` (`final=True`, tier `N1`, speedup **2.0094×**) |
| **Frozen `evaluator_sha256`** | `e844d01dedecaeaeff47039ec279bf57465e529eaa827fed40d8f6e160b010b4` |
| **Candidate `source_digest`** | `6d3303c44e6d1d0b2358caf583f9732735a220b130c0017b848fc5270ccd45e0` |
| **Session files exported** | `0` *(2026-12-08 Stage-1 run predated export_case_trace.sh and its raw agy session JSONL is no longer retained on the host; full 9-round WORK_LOG.md, FINAL.json, and sanitized turn log are preserved here, while Faster-ForgeWM-DMD includes its full raw agy session JSONL)* |
| **LLM requests** | `0` |
| **Tokens (input / cached / output)** | `0` / `0` / `0` |
| **Tool calls** | `0` |

## Included Artifacts

- `work_log`: [`WORK_LOG.md`](WORK_LOG.md)
- `final_check`: [`../results/final_official/check.json`](../results/final_official/check.json) *(kept at canonical path so `verify_case.py` resolves Gate 3 trajectories)*
- `final_pointer`: [`FINAL.json`](FINAL.json)
- `agent_turn_log`: [`agy_turn_1.txt`](agy_turn_1.txt) *(sanitized stdout turn log covering all 9 Stage-1 optimization rounds)*
- `judge_manifest`: [`../judge.sha256`](../judge.sha256) *(kept at repo root so `verify_case.py` matches all frozen judge files)*

## Round Timeline (`WORK_LOG.md`: 16 entries, 8 failed/reverted)

| # | Section | Outcome | Max Speedup Mentioned |
|---:|---|---|---:|
| 1 | Environment & Locally Measured Hardware Peaks (2x NVIDIA H20, GPUs 2,3) | `failed_or_reverted` | 2.00× |
| 2 | Round 0: Baseline Profile (`runs/r00/profile`) | `baseline` | 880.00× |
| 3 | Round 1: Exact Causal VAE Zero-Padded Prefix Cache (`FORGEWM_OPT_VAE_PREFIX_CACHE=1`) | `pass` | 3.85× |
| 4 | Round 2: Selective Action+FFN Gradient Checkpointing & Low-VRAM Streaming VAE Calibration | `failed_or_reverted` | 1.24× |
| 5 | Round 3: L0 Runtime Optimizations (`FORGEWM_OPT_L0_RUNTIME=1`) | `failed_or_reverted` | 1.26× |
| 6 | Round 4: SM90 FlashAttention-3 for Cross-Attention & Teacher-Forcing Self-Attention (`FORGEWM_OPT_FA3_CROSS_ATTN=1`, `FORGEWM_OPT_FA3_TF_SELF_ATTN=1`) | `pass` | 1.36× |
| 7 | Round 5: Batched ActionModule + Algebraic `mouse_mlp` Split + Fused Triton Mouse/Keyboard Attention (`FORGEWM_OPT_ACTION_OPT=1`) | `pass` | 880.00× |
| 8 | Round 6: Fused Triton DiT Ops (`FORGEWM_OPT_FUSED_DIT_OPS=1`) + Fused AdamW + Zero Whole-Block Checkpointing | `failed_or_reverted` | 4.00× |
| 9 | Post-Round-6 Profile (`runs/r06/profile/profile_prof.json`) | `iteration` | — |
| 10 | Round 7: Memory-Saving Fused FFN GELU+Linear (`FORGEWM_OPT_FUSED_FFN_GELU=1`) + Async Pinned CPU Activation Offload (`FORGEWM_OPT_CPU_ACT_OFFLOAD=1`) -> ZERO Gradient Checkpointing | `failed_or_reverted` | 1.93× |
| 11 | Round 8: Algebraic Per-Conv Frame-Exact `channels_last_3d` VAE Encode + 2D-Collapsed 1f Decode (`FORGEWM_OPT_VAE_FAST_CONV=1`) | `pass` | 24.00× |
| 12 | Post-Round-8 Profile (`runs/r08/profile/profile_prof.json`) | `failed_or_reverted` | — |
| 13 | Round 9: Triton Kernel Utilization Sweep (`FORGEWM_OPT_KERNEL_TUNING=1`) + CPU Offload Tuning | `failed_or_reverted` | 2.02× |
| 14 | Default-Off Verification (`runs/r09/check_default_off/check.json`) | `pass` | — |
| 15 | Final Full 4-Gate Verification (`runs/r_final/check/check.json`) | `failed_or_reverted` | 4.50× |
| 16 | Final Optimization Summary Table | `note` | 2.02× |

## Sanitization Audit

- **Redactions applied**: `{"path:workspace": 61, "runner:host_label": 42}`
- **Residual secret self-check**: `0 hits` (`PASS`)

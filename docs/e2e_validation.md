# End-to-End 4× H20 Validation

Beyond the 2-GPU frozen judge, we ran a paired **40-step end-to-end training validation** on **4× NVIDIA H20** (`world_size=4`, `total_batch_size=4`, `save_interval=20`) comparing the unmodified upstream reference (`a922c6b`) against **Faster-ForgeWM** (`3e6f6e8` with [`configs/faster_forgewm_switches.json`](../configs/faster_forgewm_switches.json)), including full FSDP checkpoint serialization at steps 20 and 40, strict checkpoint reload into an unmodified upstream model, and tensor-by-tensor parameter parity.

Machine-readable summary: [`results/e2e_4xh20/summary.json`](../results/e2e_4xh20/summary.json).

---

## 1. Summary Metrics (4× H20, 40 Steps)

| Metric | Upstream Reference (`a922c6b`) | Faster-ForgeWM (`3e6f6e8`) | Parity / Speedup |
|---|---:|---:|---:|
| World size / steps | `4 GPUs / 40 steps` | `4 GPUs / 40 steps` | Matched seed & batches |
| Steady-state step time (steps 2–40) | `10.458 s/iter` | **`5.100 s/iter`** | **`2.0507×`** (`-51.2%`) |
| Step 1 time (incl. Triton / flex compile) | `185.2 s` | **`52.8 s`** | **`3.51×` faster** |
| Total 40-step wall-clock (incl. 2× FSDP ckpt saves) | `672.3 s` | **`418.3 s`** | **`1.6073×`** (`-37.8%`) |
| Loss curve Pearson `r` (16 logged steps) | — | — | **`0.999884`** |
| Loss mean / max `\|Δloss\|` | — | — | `0.000569` / `0.001600` |
| `x0_mse` Pearson `r` / mean `\|Δ\|` | — | — | **`0.999956`** / `0.000962` |
| Step-40 checkpoint strict reload | PASS | **PASS (`strict=True`)** | `1,399 / 1,399` tensors |
| Non-finite tensors (NaN / Inf) | `0` | **`0`** | `0` in both arms |
| Step-40 checkpoint relative L2 diff | — | — | `0.002591` (`0.259%`) |
| Global weight-update cosine similarity | — | — | `0.676558` (`1,399` tensors) |

Per-stage steady-state timing breakdown on 4× H20:
- **Reference**: `vae = 1.6 s`, `fwd = 2.1 s`, `bwd = 6.6 s` → `~10.3–10.5 s/step`
- **Optimized**: `vae = 0.2 s`, `fwd = 1.5 s`, `bwd = 3.4 s` → `~5.1 s/step`

---

## 2. Step-by-Step Training Trajectory Comparison

| Step | Ref Loss | Opt Loss | `\|ΔLoss\|` | Ref `x0_mse` | Opt `x0_mse` | Ref Step Time | Opt Step Time |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `0.2253` | `0.2253` | `0.0000` | `0.0851` | `0.0852` | `185.2 s` | `52.8 s` |
| 2 | `0.1524` | `0.1521` | `0.0003` | `0.1132` | `0.1134` | `10.3 s` | `5.2 s` |
| 3 | `0.1000` | `0.0998` | `0.0002` | `0.4149` | `0.4128` | `10.3 s` | `5.1 s` |
| 4 | `0.1323` | `0.1318` | `0.0005` | `0.1756` | `0.1741` | `10.3 s` | `5.1 s` |
| 5 | `0.1598` | `0.1614` | `0.0016` | `0.0676` | `0.0687` | `10.3 s` | `5.1 s` |
| 6 | `0.1683` | `0.1692` | `0.0009` | `0.0890` | `0.0896` | `10.5 s` | `5.1 s` |
| 7 | `0.0924` | `0.0919` | `0.0005` | `0.1119` | `0.1115` | `11.0 s` | `5.1 s` |
| 8 | `0.1381` | `0.1374` | `0.0007` | `0.0987` | `0.0976` | `10.3 s` | `5.1 s` |
| 9 | `0.1851` | `0.1864` | `0.0013` | `0.1119` | `0.1124` | `10.3 s` | `5.1 s` |
| 10 | `0.1024` | `0.1027` | `0.0003` | `0.1181` | `0.1190` | `10.3 s` | `5.1 s` |
| 15 | `0.1233` | `0.1240` | `0.0007` | `0.0528` | `0.0547` | `10.9 s` | `5.1 s` |
| 20 | `0.1439` | `0.1450` | `0.0011` | `0.0634` | `0.0648` | `10.3 s` | `5.1 s` |
| 25 | `0.1386` | `0.1383` | `0.0003` | `0.0561` | `0.0557` | `10.7 s` | `5.1 s` |
| 30 | `0.0623` | `0.0623` | `0.0000` | `0.0326` | `0.0345` | `10.3 s` | `5.1 s` |
| 35 | `0.0754` | `0.0755` | `0.0001` | `0.0811` | `0.0820` | `10.3 s` | `5.1 s` |
| 40 | `0.0740` | `0.0746` | `0.0006` | `0.0770` | `0.0766` | `10.3 s` | `5.1 s` |

---

## 3. Checkpoint Compatibility & Scope Notes

- Both `checkpoint_model_000020/model.pt` and `checkpoint_model_000040/model.pt` saved cleanly under FSDP `FULL_STATE_DICT` with zero key/shape changes (`1,399 / 1,399` parameter tensors matched and strictly reloaded into the unmodified upstream model).
- **Scope note**: This validates a 40-step multi-GPU training trajectory, checkpoint serialization/reloading, and parameter parity on 4× H20, rather than a full 20,000-step Stage-1 convergence run.

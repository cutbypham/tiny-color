# `tiny-cam` Natural Color Experiment Log

## Iteration 0 — Baseline Audit (2026-12-30)

**Environment:** vivo V2116 (`mt6781`, ARM Mali-G57 MC2), `colour-science 0.4.7`, `numpy`, `scipy`, `ffmpeg`.

### 1. Track B — Current Video LUT (`cbp_natural_android_srgb_33.cube`, 33^3)
- **Range:** `0.000000 .. 0.987086`
- **Neutral axis drift:** `1.110223e-16` (`0.000 LSB`)
- **Finite-diff Jacobian:** `neg = 0 / 32,768`, `min_det = 8.069791e-06`
- **6-simplex inverted tetrahedra:** `0 / 196,608`
- **Note:** Structurally spotless, zero folding, exact neutral axis. Next step is neutralizing vivo's ISP (`TONEMAP_MODE_CONTRAST_CURVE`) so this LUT receives cleaner input.

### 2. Track A — Current RAW DRT (`RawGpuDeveloper.kt v0.9.6`, bounded `v5.1`, `c=1.18, fl=0.010, sg=1.18`)

| White `W` | Neutral Drift | `negJac` (`min_det`) | `invTet` | `CAM16-UCS` Dim / Bright | `J_HK` MAE | `+0..+3 EV` Hue Mean / Max |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `1.40` | `1.11e-16` | `0 / 32,768` (`5.27e-07`) | `0 / 196,608` | `6.15` / **`6.80`** | **`4.38`** | `3.48°` / **`13.00°`** |
| `1.80` | `1.11e-16` | `0 / 32,768` (`5.86e-07`) | `0 / 196,608` | `6.10` / **`7.24`** | **`5.28`** | `3.45°` / **`12.79°`** |
| `2.40` | `1.11e-16` | `0 / 32,768` (`6.08e-07`) | `0 / 196,608` | `6.14` / **`7.62`** | **`5.94`** | `3.05°` / **`12.39°`** |

- **Pass:** Zero negative Jacobian voxels, zero inverted 6-simplex tetrahedra, machine-zero neutral drift.
- **Gap (Iteration 2 target):** `Bright Android CAM16-UCS` (`6.80-7.62` vs `<= 6.5` gate), `J_HK MAE` (`4.38-5.94` vs `<= 3.5` gate), and max hue drift (`12.39-13.00°` vs `<= 12.0°` gate) are elevated because `sg = 1.18` + `fl = 0.010` darkens midtones slightly too much for an `80 cd/m^2` Bright surround.

### 3. Track A — vivo V2116 Camera 0 Factory DNG `ForwardMatrix1/2` Audit
- **D65 (`6504K`, `t_mired = 0.000`):** `D50_colsum = [0.9642, 1.0, 0.8252]`, `Rec709_rowsum = [0.9997, 1.0001, 1.0001]`, `cond = 2.12`
- **Mixed LED (`4100K`, `t_mired = 0.459`):** `D50_colsum = [0.9642, 1.0, 0.8252]`, `Rec709_rowsum = [0.9997, 1.0001, 1.0002]`, `cond = 2.18`
- **Tungsten A (`2856K`, `t_mired = 1.000`):** `D50_colsum = [0.9642, 1.0, 0.8252]`, `Rec709_rowsum = [0.9997, 1.0001, 1.0002]`, `cond = 2.43`
- **Finding:** Camera 0 has clean, well-conditioned, D50-normalized factory dual-illuminant `ForwardMatrix1/2` matrices ready to replace or benchmark against runtime `COLOR_CORRECTION_TRANSFORM`.

### 4. Track C — Field Media Baseline (15 Photos + 2 Videos, 2026-12-30, pre-`v0.9.6`)
- **Photos (`TC_RAW_*.jpg`):** `p01 = 0.040-0.166`, `p50 = 0.379-0.441`, `p99 = 0.681-0.894`, `blk% = 0.00%` on 12/15 shots.
- **Videos (`TC_*.mp4`):** `p01 = 0.022-0.032`, `p50 = 0.265-0.277`, `p99 = 0.926-0.960`, `sat50 = 0.455-0.548`.

## Next Hypothesis — Iteration 1
**Hypothesis:** Using inverse-CCT (mired) interpolated factory DNG `ForwardMatrix1/2 -> Bradford D50->D65 -> Linear Rec.709` in `RawGpuDeveloper.kt` will improve neutral accuracy and reduce mixed-lighting color cast compared to MediaTek's runtime `COLOR_CORRECTION_TRANSFORM`.

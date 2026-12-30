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

## Iteration 2 — Bounded DRT Pareto Sweep (2026-12-30)

**Tool:** `tiny-cam/optimize_drt.py` (72 configs: `c in {1.10, 1.15, 1.18}`, `fl in {0.000, 0.004, 0.007, 0.010}`, `sg in {1.00, 1.05, 1.08, 1.12, 1.14, 1.18}`, worst-case across `W in {1.40, 1.80, 2.40}`).

| Candidate | `dim` | `bright` | `J_HK` MAE | `+0..+3 EV` Hue Mean / Max | `33^3` `negJac` / `invTet` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline `v0.9.6` (`c=1.18, fl=0.010, sg=1.18`) | **`6.15`** | `7.62` | `5.94` | `3.48°` / `13.00°` | `0` / `0` |
| Best Bright (`c=1.18, fl=0.010, sg=1.00`) | `8.82` | **`4.68`** | **`1.52`** | `3.25°` / `13.63°` | `0` / `0` |

**Key Findings:**
1. Dropping `sg` from `1.18` to `1.00` (while keeping `fl = 0.010` for crisp lens-haze blacks) slashes `Bright CAM16-UCS` from `7.62 -> 4.68` and `J_HK MAE` from `5.94 -> 1.52` (`3.9x` improvement) with `0` negative Jacobian voxels and `0` inverted 6-simplex tetrahedra.
2. **Theorem 2 confirmed:** No single `sg` simultaneously minimizes both `Dim 20 cd/m^2` and `Bright 80 cd/m^2`. Resolve Dim uses `1.14-1.18`; Android phone viewing should target `1.00-1.05`.
3. **Remaining `hMax` gap (`13.00-13.63°` vs `<= 12.0°` gate):** Likely driven by Stage 1 `gamut_threshold = 0.90` in `RawGpuDeveloper.kt` (vs `0.95` in `v5.1`). Next sweep will add `gamut_threshold` + `abney_fix`.

## Verified Hardware Constraints (vivo V2116 / `mt6781`, 2026-12-30)
- **DO NOT enable `TONEMAP_MODE_CONTRAST_CURVE` on MediaTek `mt6781`:** Crashes `cameraserver` with a native stack buffer overflow (`__stack_chk_fail`) inside `/vendor/lib64/libcam.isptuning.so` (`NSIspTuning::GgmMgr::array_to_GMA` <- `setTonemapCurve_Red`). Keep default Camera2 ISP curve for video mode (fixed in `tiny-cam v0.9.9`).
- **Aux lenses locked out for 3rd-party apps on vivo V2116:** Hardware has Camera `2` (`1.65mm`, `3264x2448`, 8MP ultrawide, `FULL` + `RAW`) and logical Camera `4` (`0` + `2`), but vivo Funtouch OS only returns `cameraIdList = [0, 1]` and blocks `getCameraCharacteristics("2")`/`("4")` from non-whitelisted apps. Keep auto-detection in `tiny-cam` so `0.6x` unlocks automatically on open phones (Pixel Pro, Xperia, etc.).
- **GLSL helper declaration order rule:** Always declare helpers (`cfaKind`) **before** any caller (`fetchLin`) in OpenGL ES 3.0 shaders; never skip a live shot smoke-test after editing `RawGpuDeveloper.kt`.

## Last Analyzed Media Cutoff
- **Photos (`TC_RAW_*.jpg`):** `20261230_145941` (`15` shots analyzed pre-`v0.9.6`)
- **Videos (`TC_*.mp4`):** `20261230_124508` (`2` clips analyzed pre-`v0.9.6`)
- **Command to check only new shots:** `python tiny-cam/audit_tinycam_color.py --audit-media <folder> --since 20261230_145941`

## Next Hypotheses
- **Iteration 1:** Compare inverse-CCT (mired) interpolated factory DNG `ForwardMatrix1/2 -> Bradford D50->D65 -> Linear Rec.709` against MediaTek's runtime `COLOR_CORRECTION_TRANSFORM`.
- **Iteration 3:** Test `gamut_threshold = 0.95` in `optimize_drt.py` to pull `+0..+3 EV` max hue drift below `12.0°`.

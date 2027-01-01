# `tiny-cam` Natural Color Research

Rigorous, reproducible color-science research workspace for **tiny-cam** (`com.cutbypham.tinycam`), modeled after the 70-iteration adversarial `v5.1` D-Log M research pipeline.

## Goals & 3 Research Tracks

- **Track A (10-bit `RAW_SENSOR` Photos):** Replace generic/unbounded approximations with a mathematically verified, device-calibrated pipeline using Camera 0's factory DNG dual-illuminant matrices, bounded 10-bit dynamic range, highlight recovery, veiling-flare compensation, and zero-inversion perceptual DRT.
- **Track B (Camera2 ISP Video & Live Preview):** Audit and upgrade the 33^3 `GL_RGBA16F` tetrahedral `.cube` LUT (`cbp_natural_android_srgb_33.cube`) and test `TONEMAP_MODE_CONTRAST_CURVE` ISP neutralization so vivo's built-in smartphone sharpening/contrast doesn't fight our LUT.
- **Track C (Cross-Camera Equivalence):** Align `tiny-cam` RAW photos, `tiny-cam` HEVC video, and DJI Osmo Action 4 `v5.1` footage under shared CIECAM16 / Hellwig 2022 perceptual targets.

## Target Hardware Baseline (Verified via `dumpsys media.camera`)

- **Device:** vivo V2116 (`mt6781`, MediaTek Helio G96, ARM Mali-G57 MC2, OpenGL ES 3.2)
- **Camera 0 (Back Main):** `FULL` hardware level, `PER_FRAME_CONTROL`
  - `colorFilterArrangement`: `BGGR`
  - `blackLevelPattern`: `[64, 64, 64, 64]`
  - `whiteLevel`: `1023` (10-bit RAW, `959` linear levels)
  - `maxAnalogSensitivity`: `1550` (back) / `1600` (front)
  - `postRawSensitivityBoostRange`: `[100, 100]`
  - `availableLensShadingMapModes`: `[0 (OFF), 1 (ON)]`
  - `availableToneMapModes`: `[0 (CONTRAST_CURVE), 1 (FAST), 2 (HIGH_QUALITY)]`
  - `availableVideoStabilizationModes`: `[0 (OFF), 1 (ON)]`
- **Factory DNG Dual-Illuminant Matrices (`referenceIlluminant1 = D65`, `referenceIlluminant2 = 17 / Standard Light A 2856K`):**
  - `colorTransform1` (`XYZ_D65 -> Cam`): `[43699, -10413, -5619; -37614, 91081, 9373; -9036, 17377, 39559] / 65536`
  - `colorTransform2` (`XYZ_A -> Cam`): `[100366, -30776, -14094; -31210, 94721, 439; -4702, 15645, 15267] / 65536`
  - `forwardMatrix1` (`WB Cam -> XYZ_D50`, D65): `[44115, 12782, 6293; 18100, 53622, -6187; 1419, -15234, 67896] / 65536`
  - `forwardMatrix2` (`WB Cam -> XYZ_D50`, Ill. A): `[37650, 12059, 13481; 12702, 48849, 3984; -950, -34648, 89680] / 65536`

## Hard Acceptance Gates

| Metric | Gate |
| :--- | :--- |
| Inverted 6-simplex tetrahedra (33^3 lattice) | `0 / 196,608` |
| Finite-diff Jacobian negative voxels (33^3) | `0 / 29,791` |
| Neutral axis drift (`R,G,B` spread) | `<= 1e-5` (`< 0.01 LSB`) |
| CIECAM16-UCS vs `1000 cd/m^2` daylight (Bright Android 80 cd/m^2) | `<= 6.5` (Dim 20 cd/m^2 `<= 8.0`) |
| Hellwig 2022 `J_HK` MAE | `<= 3.5` |
| `+0..+3 EV` exposure-sweep CAM16 hue drift | `<= 3.5 deg` mean, `<= 12 deg` max |
| Full 16MP RAW dev + JPEG save latency (vivo V2116) | `<= 1.8s` warm |
| Live video preview frame rate | Locked `30 fps` CFR |

## 8-Iteration Research Roadmap (Proof -> Falsification -> Self-Correction)

- **Iter 0 (Baseline, Done):** Audit existing `cbp_natural_android_srgb_33.cube`, `RawGpuDeveloper.kt v0.9.6` bounded DRT, factory DNG `ForwardMatrix1/2`, and 15-photo / 2-video field dataset.
- **Iter 1 (Dual-Illuminant DNG `ForwardMatrix` vs HAL CCM):** Compare inverse-CCT (mired) interpolated `ForwardMatrix1/2 -> Bradford D50->D65 -> Rec.709` against runtime `CaptureResult.COLOR_CORRECTION_TRANSFORM` across daylight, indoor LED, and tungsten shots.
- **Iter 2 (Bounded 10-bit RAW DRT Optimization):** Tune `W`, `contrast`, `fl`, and `surround_gamma` to eliminate any highlight/shadow compression bias while keeping `0` inverted 6-simplex tetrahedra and crisp `p01`/`p99`.
- **Iter 3 (`TONEMAP_MODE_CONTRAST_CURVE` Video ISP Neutralization):** Test linear/gentle custom curve in Camera2 video mode to remove vivo's baked-in ISP contrast/saturation pump before our LUT runs.
- **Iter 4 (Certified `v2` 33^3 Video LUT):** Generate and verify a fresh `v5.1`-grade 33^3 LUT tailored specifically to Camera2 video ISP output (zero banding, `0` inverted tetrahedra).
- **Iter 5 (Paired Photo / Video / Action 4 Calibration):** Shoot same-scene paired frames and verify neutral drift, skin tone angle, and exposure parity across all three pipelines.
- **Iter 6 (Highlight Clip & Demosaic Stress):** Stress-test clipped green LEDs, neon signs, blue sky gradients, and fine repeating textures (check zippering & magenta recovery).
- **Iter 7 (Display-P3 OLED & ICC Profile Management):** Evaluate sRGB vs Display-P3 JPEG/video tagging and rendering on wide-gamut Android OLED panels.
- **Iter 8 (Field Stress & Latency Regression):** Validate real-world battery, thermals, and `< 1.8s` warm RAW latency across a full day of vlog shooting.

## How to Run the Audit Script

Using the workspace Python 3.12 color venv (`numpy`, `scipy`, `colour-science`): `--all` also checks the sRGB-to-SMPTE 170M transfer bridge on a dense code ramp.

```powershell
& "$env:LOCALAPPDATA\cbp-color-venv\Scripts\python.exe" research\natural-color\audit_tinycam_color.py --all
```

To also audit a local folder of TinyCam `TC_*.jpg` and `TC_*.mp4` captures (kept out of Git under `research/natural-color/samples/`):

```powershell
& "$env:LOCALAPPDATA\cbp-color-venv\Scripts\python.exe" research\natural-color\audit_tinycam_color.py --all --audit-media research\natural-color\samples --compare-pairs
```

The media audit accepts TinyCam's current `TC_*.jpg` HAL JPEG names as well as older `TC_RAW_*.jpg` names. It labels encoded-domain percentiles as `Y'`; `--compare-pairs` decodes JPEG sRGB and video BT.709 transfer functions before reporting midtone channel-balance and luminance consistency.

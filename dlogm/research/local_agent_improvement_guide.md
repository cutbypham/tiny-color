# Local AI-Agent Self-Improvement Playbook: DJI Osmo Action D-Log M `v5.1` LUT Pipeline

```yaml
guide_id: local-agent-dlogm-v51-playbook
baseline_version: v5.1 (70 verified red-team iterations)
companion_files:
  - generate_dlogm_luts.py
  - dlogm-true-to-eye-20iter-handoff.md
required_tools:
  python: "3.10+ (numpy, scipy, colour-science>=0.4.7, opencv-python)"
  media: "ffmpeg (with zscale filter)"
  optional_targets: "DaVinci Resolve (DCTL/65^3 .cube), Android Studio / ADB (GLES 3.0 / Vulkan 33^3 .cube)"
```

This playbook tells a local AI coding agent exactly how to advance the `v5.1` DJI Osmo Action D-Log M color pipeline from **math-certified priors** to **hardware-verified ground truth** across DaVinci Resolve and Android, without regressing any of the 70 verified mathematical invariants.

## 1. Non-Negotiable Acceptance Gates (Run Before & After Every Change)

Every code or parameter edit MUST pass these exact checks under `python3 -W error`:

```bash
python3 -W error generate_dlogm_luts.py --model luttie --verify --audit-math
python3 -W error generate_dlogm_luts.py --model freeman_c1 --android-gamut both --verify --audit-math
python3 -W error generate_dlogm_luts.py --synthetic-calibration-demo
```

| Invariant | Required Gate | `v5.1` Certified Baseline (`luttie`) |
| :--- | :--- | :--- |
| Interior Jacobian folding (`33³` / `65³`) | `0 / 29,791` and `0 / 250,047` | `0 / 29,791` and `0 / 250,047` |
| **All 6-simplex tetrahedra** (`33³` / `65³`) | **`0 / 196,608` and `0 / 1,572,864`** | **`0 / 196,608` (`+1.35e-16`) & `0 / 1,572,864` (`+1.69e-18`)** |
| Neutral-axis drift ($\max |R-G, G-B|$) | `<= 1e-12` | `1.11e-16` |
| Resolve Dim CAM16-UCS (`L_A=20`, Dim) | `<= 7.50` (beats `8.07` clip floor) | `7.36` |
| Android Bright CAM16-UCS (`L_A=80`, Avg) | `<= 6.00` | `5.77` |
| Hellwig 2022 $J_{HK}$ MAE (Dim / Bright) | `<= 3.00 / <= 3.00` | `2.84 / 2.81` |
| 65³ Tetrahedral Max ΔE00 / $\Delta E_{ITP}$ P99 | `<= 0.15 / <= 0.35` | `0.093 / 0.278` |
| Extreme fuzzing (`[-50, 100]` + denormals) | Zero NaN/Inf, outputs strictly in `[0, 1]` | Verified across 10,000 samples |

**Metric Rule**: Never optimize cross-surround DRT parameters using raw scene-to-display $\Delta E_{00}$ or $\Delta E_{ITP}$—both invert Dim surround ground truth (`gamma = 1.00` vs. `1.14`). Use **CIECAM16-UCS** and **Hellwig 2022 $J_{HK}$** for cross-surround appearance, and $\Delta E_{00}$ / $\Delta E_{ITP}$ strictly for same-surround LUT discretization.

## 2. Phase A (P0) — Real DJI Osmo Action 4 Hardware Calibration

Pure mathematics has reached its ceiling; the highest-leverage improvement is replacing community curve priors (`luttie` / `freeman_c1`) with real 10-bit HEVC brackets from the target camera.

### Step A1 — Capture Checklist for the Human Operator

1. **Bare Glass Only**: Remove any K&F Concept Black Diffusion 1/4 (`84%` transmittance, `0.441 EV` shadow bias), UV, or ND filters. Clean the front lens glass.
2. **Camera PRO Manual Settings**: 4K 4:3, 25fps, **10-bit D-Log M**, **Efficiency (HEVC)**, **RockSteady OFF**, **ISO 100** locked, **Texture `-2`**, **Noise Reduction `-1` or `-2`**.
3. **Framing**: Tripod-mount squarely at a 24-patch X-Rite / Calibrite ColorChecker Classic tilted ~15° off specular axis. Keep the entire chart inside the **central 25% of frame width (`r <= 0.26`)** to stay under `0.05 ΔE00` corner vignetting. If lighting is uneven, capture a second 180° upside-down pass and average both (`10×` gradient cancellation).
4. **Daylight D65 Set (`5600 K` locked WB)**: Record 1–2s clips at **7 incommensurate shutters**: `1/50, 1/60, 1/100, 1/120, 1/240, 1/480, 1/960` (keep Patch 19 white `< 0.92` on the `1/60` anchor clip).
5. **Warm Tungsten / Indoor Set (`2850–3200 K` locked WB)**: Record one well-exposed `0 EV` clip under tungsten halogen or CRI 95+ warm LED to enable Adobe DNG dual-illuminant mired interpolation (`--mired-cct`).

### Step A2 — Exact 10-Bit Frame Extraction (Local Agent)

Decode respecting DJI's exact **BT.709 Limited (`64–940`)** VUI metadata into 16-bit PNGs (never let FFmpeg default to BT.601 or full range):

```bash
mkdir -p frames_16bit
for clip in clips/*.MP4; do
  name=$(basename "$clip" .MP4)
  ffmpeg -i "$clip" -vf "select='between(n,10,24)',zscale=matrixin=709:rangein=limited:range=full,format=rgb48le" \
    -vsync 0 "frames_16bit/${name}_%02d.png"
done
```

### Step A3 — Automated Patch ROI Extractor (Build This Script)

Write `extract_brackets_json.py` using OpenCV + NumPy with these mandatory guards:

- **Temporal Median**: Compute the per-pixel median across the 15 extracted 16-bit frames (`uint16 / 65535.0`) per bracket to suppress shot noise and sensor hot pixels.
- **Strict Inner-50% Patch Crop**: Erode every ColorChecker patch bounding box by **>= 25% on all four sides** (eliminating both 4:2:0 chroma subsampling bleed of up to `25.51 ΔE00` and sharpening halos to `<= 0.001 ΔE00`).
- **Output `brackets.json`** matching `generate_dlogm_luts.py`'s schema:

```json
{
  "camera_name": "osmo_action4_verified",
  "neutral_reflectances": [0.9001, 0.5910, 0.3620, 0.1977, 0.0900, 0.0313],
  "brackets": [
    {"shutter": "1/50",  "exposure_ratio": 1.2,     "codes": [0.78, 0.69, 0.60, 0.51, 0.39, 0.25]},
    {"shutter": "1/60",  "exposure_ratio": 1.0,     "codes": [0.75, 0.66, 0.57, 0.48, 0.36, 0.22]},
    {"shutter": "1/100", "exposure_ratio": 0.6,     "codes": [0.68, 0.59, 0.50, 0.41, 0.29, 0.16]},
    {"shutter": "1/120", "exposure_ratio": 0.5,     "codes": [0.65, 0.56, 0.47, 0.38, 0.26, 0.14]},
    {"shutter": "1/240", "exposure_ratio": 0.25,    "codes": [0.55, 0.46, 0.37, 0.28, 0.18, 0.09]},
    {"shutter": "1/480", "exposure_ratio": 0.125,   "codes": [0.45, 0.36, 0.27, 0.19, 0.11, 0.05]},
    {"shutter": "1/960", "exposure_ratio": 0.0625,  "codes": [0.35, 0.26, 0.18, 0.12, 0.06, 0.03]}
  ],
  "colorchecker_0ev_rgb": [[0.0, 0.0, 0.0]],
  "colorchecker_tungsten_rgb": [[0.0, 0.0, 0.0]],
  "tungsten_cct_k": 2856.0
}
```

### Step A4 — Calibrate, Generate & Audit

```bash
python3 -W error generate_dlogm_luts.py \
  --calibrate-brackets brackets.json \
  --estimate-glare \
  --refine-shutters \
  --save-calibration action4_verified.json

python3 -W error generate_dlogm_luts.py \
  --model custom \
  --custom-model-json action4_verified.json \
  --mired-cct 5600 \
  --android-gamut both \
  --verify --audit-math \
  --audit-json action4_verified_audit.json
```

**Success Targets**: `oetf_stop_err_mean_ev <= 0.015`, `cc24_de00_mean <= 0.85`, `cc24_tungsten_de00_mean <= 1.00`, `0 / 196,608` and `0 / 1,572,864` inverted simplices. Also log the EV difference between the recovered Action 4 curve and Luttie (`18% = 0.4068`) / `freeman_c1` (`18% = 0.3500`).

## 3. Phase B (P1) — Native DaVinci Resolve `.dctl` Port

Eliminate even the `0.093 ΔE00` 65³ cube discretization error by porting `v5.1` (`gamut_threshold = 0.90`, `gamut_power = 1.5`, `norm_power = 6.0`, `highlight_bleach = 0.72`, `abney_fix = 0.15`, `hunt_sat = 1.12`, `M_V5_ABNEY_CONVEX`) to a native DaVinci Resolve DCTL:

1. Expose UI sliders for `Exposure (EV)`, `Mired CCT (2856–6504 K)` (blending `M_D65` and `M_A`), `Surround Gamma` (`1.14` Dim / `1.19` Dim-opt / `1.34` Dark Cinema / `1.00` Bright), and `Input Range` (`Full` vs. `Video 64–940`).
2. **Bit-Exact Parity Test**: Render a synthetic 65³ HaldCLUT / ramp TIFF through both `generate_dlogm_luts.py` and the `.dctl` in DaVinci Resolve (32-bit float timeline); assert `max(|DCTL - Python|) < 1e-5` across all `274,625` lattice points.
3. **macOS QuickTime Guard**: Never evaluate Resolve exports through macOS Rec.709-A (`gamma 1.96`, which introduces `5.68 mean / 7.41 max ΔE00` shift); validate directly against a BT.1886 (`gamma 2.4`) reference monitor or exported 16-bit TIFF scopes.

## 4. Phase C (P2) — Android GPU Hardware Verification

1. **Texture & Precision**: Upload the 33³ `.cube` (Red-fastest) into `GL_RGBA16F` (`VK_FORMAT_R16G16B16A16_SFLOAT`) with `GL_NEAREST` + `GL_CLAMP_TO_EDGE`, and use the `highp` FP32 4-fetch 6-simplex `texelFetch` shader from `dlogm-true-to-eye-20iter-handoff.md` Section 5.2 (avoids both `4.0 LSB` `RGBA8`/Mali `mediump` neutral tint and the `1.91 ΔE00` `0.5/N` half-texel bug).
2. **Startup Corner-Canary Self-Test**: On LUT load, assert `lut[32, 0, 0].r > lut[32, 0, 0].b` to catch R/B axis-transpose bugs (`49.96 ΔE00`) automatically.
3. **Wide-Gamut OLED Surface**: Pair `*_android_display_p3_33.cube` with `DataSpace.DATASPACE_DISPLAY_P3` (eliminates `3.86 ΔE00` unmanaged P3 oversaturation) and enforce `COLOR_STANDARD_BT709` + `COLOR_RANGE_LIMITED` on `MediaCodec` decode.
4. **On-Device Ramp Test**: Feed a synthetic 10-bit HEVC BT.709 Limited grey+color ramp MP4 through the Android app, capture the rendered `RGBA16F` framebuffer via ADB, and assert `neutral_tint == 0.000 LSB` and `max_de00 <= 0.85` vs. Python reference.

## 5. Phase D (P3) — Empirical Dynamic-Range Lab Profiling

No independent IMATEST/Xyla-21 dynamic-range tests exist for Osmo Action 4 / 5 Pro / 6. Compute the first empirical usable dynamic range directly from Phase A's 7-shutter frames:

1. For each neutral patch across all 7 shutters, measure spatial standard deviation $\sigma_{ij}$ in linear light (via the recovered inverse OETF) and compute $\text{SNR}_{ij} = \mu_{ij} / \sigma_{ij}$.
2. Interpolate the exact stop count from peak clip (`code = 0.99`) down to **`SNR = 2`** (high-quality grading floor) and **`SNR = 1`** (absolute noise floor), and log the result to verify DJI's ~12–13.5 stop marketing figures.

## 6. Autonomous Red-Team Loop Protocol & Do-Not-Repeat Guardrails

Whenever the local agent proposes a new change (Iteration `71+`), enforce this 5-step loop:

1. **Hypothesize**: State one falsifiable metric target (e.g., "Reduce Orange +4 EV hue drift below `10°` without breaking 6-simplex positivity").
2. **Implement**: Edit in an isolated branch or test script.
3. **Attack**: Run `--audit-math`, exact 6-simplex orientation (`0` inverted), 10,000-sample extreme fuzzing, and held-out multi-illuminant spectra.
4. **Decide**: Keep the change **only** if it Pareto-improves the target with **zero** regression on any Section 1 hard gate; otherwise revert and log the dead end.
5. **Document**: Append the iteration number, exact metrics, and verdict to `dlogm-true-to-eye-20iter-handoff.md`.

### Falsified Dead Ends (Never Re-Test)

- **Gamut compression**: Hard OKLab cusp clamp (`40.47%` negJac), isotropic `max(dist)` guard (`117` negJac), `gamut_threshold >= 0.95` (`286+` inverted boundary simplices), or `gamut_threshold <= 0.80` (`-10.53°` Orange twist).
- **Tonescale & matrix**: `highlight_bleach < 0.70` (white-corner negative eigenvalue), AgX outset `beta = 0.92` (`158°` skin flip), pure Luma $Y$ norm, H–K weighted $L_p$ norm, or nonlinear single-illuminant CCMs (`PCC2`, `RP2`, `TPS-3D`).
- **Calibration & GPU**: Integer-stop-only (`2^n`) brackets, Debevec hat weights on log toes, calibrating with Black Diffusion 1/4 mounted, pure 33³ on scene-linear (`20.03 ΔE00`), `RGBA8` / `GL_SRGB8_ALPHA8` / `mediump` FP16 LUT sampling, or BT.1886 `L_B = 0.0008` black lift (`3.65 ΔE00` OLED black wash).

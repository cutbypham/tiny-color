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

## Iteration 3 — Flash Highlight Headroom (2027-01-01)

**Field media:** New `tiny-cam 0.9.11` captures from the vivo V2116 were audited with `--audit-media`.

- Two flash-fired close-ups had `p99 = 0.958 / 0.950` and `11.34% / 12.85%` of pixels at or above the clipping threshold.
- The nearby no-flash high-ISO frame had `0.01%` clipped pixels, so its visible noise is a separate low-light issue.
- Outdoor frames had `5.97%–13.28%` clipped pixels, with bright sky likely contributing; these still need matched-exposure comparison.

**Change:** `RawToJpegPipeline.kt` now uses a `0.87` p98 target and a final highlight cap only when flash is reported. The normal capture gain path is unchanged. The `0.87` target accounts for the existing `1.15x` blend ceiling, keeping the p98 RAW estimate near `1.0` before the display transform.

**Tiny Color decision:** Keep the Android video and DJI D-Log M LUTs unchanged. These are already-developed sRGB camera JPEGs without a color chart or controlled lighting, so they cannot ground a colorimetric LUT retune.

**Validation status:** The field audit is complete. A same-scene flash A/B after installing the updated build is still needed before treating the gain adjustment as confirmed.

## Iteration 4 — Flash Pair Red Team (2027-01-01)

**Matched tabletop pair:** TinyCam 0.9.12 on vivo V2116, same framing and objects; no-flash was `1/33 s, ISO 10707`, flash was `1/100 s, ISO 1156`.

- Whole-frame audit: no-flash `p99=0.847`, `clip=0.08%`; flash `p99=0.977`, `clip=10.10%`.
- The whole-frame black-pixel metric is misleading because the flash frame leaves the dark tabletop near black. On a mask of visible objects from the no-flash frame, flash raised median luminance `0.462 -> 0.664` and p90 `0.794 -> 0.967`, while `31.3%` of those visible pixels hit the clipping threshold.
- **Red-team finding:** The 0.9.12 global flash gain cap did not control highlight clipping and reduced shadow lift. Flash still clearly reduced high-ISO grain and brightened the objects, but glossy/pale areas lost detail.

**0.9.13 change:** Restore the normal exposure-gain path. For fired-flash frames, anchor the RAW p98 after gain to a lower white point in the existing Michaelis-Menten display curve (`y1=0.88`) so midtones keep exposure while highlights roll off. The non-flash curve and WB logic remain unchanged.

**Color decision:** The pair shows flash WB is cooler than ambient AWB, but the tabletop scene has no neutral reference. Keep camera WB and LUTs unchanged until a neutral card is included in a matched pair.

**Follow-up:** The 0.9.13 phone result is recorded under Iteration 5; it showed the shoulder needed a lower white point.

## Iteration 5 — Stronger Flash Shoulder (2027-01-01)

**0.9.13 result:** In the next tabletop pair, flash used `1/100 s, ISO 4321` versus no-flash `1/33 s, ISO 16262`. Whole-frame clip was `0.00%` vs `10.75%`. On the visible-object mask, flash luminance p50/p99 was `0.410 -> 0.879 / 0.718 -> 0.993`, while median saturation was `0.486 -> 0.156` and `40.8%` of visible pixels clipped. The camera's flash exposure varied substantially from the previous pair, so compare behavior by direction and quality rather than treating these pairs as a calibrated exposure test.

**0.9.14 change:** Keep the p98-based flash-only shoulder but lower its white point from `y1=0.88` to `y1=0.72`. This should protect reflective detail and retain more object chroma while leaving the 18% anchor and the non-flash curve unchanged.

**0.9.14 field validation:** Two repeat flash shots at `1/100 s, ISO 1156` returned nearly identical `p99=0.895 / 0.896`, `clip=0.64% / 0.64%`, and whole-frame `sat50=0.291 / 0.286`. Against the 0.9.12 flash at the same shutter and ISO, whole-frame `p99/clip/sat50` improved from `0.977 / 10.10% / 0.077` to `0.895 / 0.64% / 0.291`. On a visible-object mask, clipping fell `44.5% -> 3.6%` and median saturation rose `0.145 -> 0.343`.

**Flash vs no-flash:** In the 0.9.14 tabletop pair (`1/33 s, ISO 24647` no-flash; `1/100 s, ISO 1156` flash), the visible-object mask had luminance p50/p90 `0.308 / 0.443` without flash and `0.750 / 0.862` with flash. Clip was `0.0% / 3.6%`. Visible-object median `R/G` moved `1.147 -> 1.107` and `B/G` moved `0.787 -> 0.847`, closer to neutral on this scene. The flash frame is brighter and cleaner; the AWB change and saturation shift remain scene-dependent because no neutral chart was present.

**Validation status:** 0.9.14 is built and installed on the vivo V2116; matched and repeat flash captures confirm the highlight and color improvement against 0.9.12.

## Iteration 6 — AUTO WB vs 5600K (2027-01-01)

**0.9.14 WB A/B:** With AUTO WB, the flash frame (`1/100 s, ISO 1238`) measured `p99=0.894`, `clip=0.63%`, and `sat50=0.292`. The earlier 5600K-locked flash (`1/100 s, ISO 1156`) measured `p99=0.895`, `clip=0.64%`, and `sat50=0.291`.

- Flash render is effectively unchanged across the two WB modes in this scene.
- The ambient no-flash frame shifts warmer under AUTO (`R/G=1.44, B/G=1.17`) than under 5600K lock (`R/G=1.26, B/G=1.20`), but the object scene has no neutral target to prove which is more accurate.
- **Decision:** Keep the existing 5600K user setting and do not add a flash-specific WB bias or change Tiny Color LUTs from these props.

**Phone state:** Restored WB to 5600K and flash to Off after the A/B.

## Iteration 7 — Bright-Phone DRT and Video Recheck (2027-01-01)

**Tiny Color sweep:** Re-ran all 72 RAW DRT candidates. With `c=1.18`, `fl=0.010`, and `sg=1.05`, the worst-case errors across `W={1.40, 1.80, 2.40}` were `dim=7.71`, `bright=5.06`, `J_HK=2.48`, and hue mean/max `3.29° / 13.36°`. The 33³ lattice had `0` negative Jacobians and `0` inverted tetrahedra (`min_det=4.04e-07`). Against the current `sg=1.18` baseline (`dim=6.15`, `bright=7.62`, `J_HK=5.94`, hue mean/max `3.48° / 13.00°`), this improves bright-viewing color error and keeps the dim error under its gate, while the hue-max gate remains missed.

**0.9.15 change:** Set RAW Stage 6a surround gamma from `1.18` to `1.05`, the less aggressive bright-phone candidate. Built and installed version `0.9.15` (`versionCode=91`) on vivo V2116.

**Ambient field check:** The `0.9.14` baseline at `1/33 s, ISO 10707` measured `p99=0.871`, `clip=0.15%`, `R/G=1.16`, `B/G=0.96`, `sat50=0.333`. Three stable `0.9.15` repeats at `1/33 s, ISO 31000` measured `p99=0.420–0.425`, `clip=0.00%`, `R/G=1.30–1.32`, `B/G=1.24`, `sat50=0.448–0.452`. The ISO changed by about `1.5 EV` and the channel ratios also shifted, so these frames are not a valid matched-exposure color comparison; they do not confirm or falsify the gamma change in the field.

**Flash spot check:** `0.9.15` at `1/100 s, ISO 1238` measured `p99=0.905`, `clip=0.70%`, and `sat50=0.250`. The nearby `0.9.14` flash reference at `1/100 s, ISO 1156` measured `0.895 / 0.64% / 0.291`; the small exposure and scene differences prevent attributing the delta to gamma. The flash-only shoulder remains enabled.

**Video recheck:** Recorded a 5.75-second `HEVC` clip at `1440x1920`, BT.709 primaries/transfer/matrix, limited range. The audit measured `clip=0.00%`; `black=31.85%` reflects this dim tabletop scene. The 33³ LUT remains structurally clean (`0` folds, exact neutral axis), but the clip has no neutral/color target, so no LUT retune is justified from it.

**Phone state:** Returned to photo mode with `5600K` WB and flash Off.

## Iteration 8 — HAL JPEG, Screen Flash, and Maximum HEVC (2027-01-01)

**Build:** TinyCam `0.9.17` (`versionCode=93`) built and installed on vivo V2116. Still capture now requests Camera2 HAL JPEG at quality 100 and saves the delivered JPEG bytes directly; the RAW-to-JPEG source classes were removed. The uncalibrated creative LUT stays disabled.

**Rear still pair:** The no-flash frame was `1/50 s, ISO 2983`; the flash frame was `1/50 s, ISO 2480`, and the HAL EXIF says the flash fired. In the captured room scene the flash frame visibly lifts the subject. This is a useful exposure check, not a calibrated color or clipping result.

**Front screen flash:** The app logged full-white `0xFFFFFFFF` and window brightness `1.0`, then restored the normal preview after capture. The screen-flash frame was `1/33 s, ISO 2675`; the no-flash frame was `1/33 s, ISO 1984`. The props and phone position were not controlled well enough to quantify the light contribution. A short display flash works, but its exposure benefit still needs a repeat with a fixed subject distance and neutral target.

**JPEG color metadata:** Rear and front HAL JPEGs are `4608x3456` and `4080x3060`. ExifTool reports EXIF `ColorSpace=sRGB` while the embedded ICC profile describes `Display P3` (software tag: `MediaTek Camera Application`). TinyCam preserves the HAL bytes unchanged. The profile/EXIF disagreement is an OEM output finding; it is not evidence that either color space is the scene's true color.

**Video input:** `SurfaceTexture.getDataSpace()` logged `0x0` (`UNKNOWN`) on the V2116. The record shader still has no source dataspace to select a mathematically proven transfer/primary conversion from. Keep the neutral camera look and avoid retuning the Tiny Color LUT from this uncontrolled room scene.

**HEVC upload file:** `c2.mtk.hevc.encoder` reported a `50,000,000` bit/s ceiling. The 2.87-second v0.9.17 clip encoded as HEVC Main, `1440x1920`, `yuv420p` limited range, about `29.9 fps` and `50.19 Mb/s`; ffprobe reports BT.709 primaries, transfer, and matrix. Encoder setup and muxing succeeded, though Android reports `sizeRateSupported=false` for `1440x1920 @ 30 fps`. Verify a longer clip for stability and heat before treating the ceiling as a robust everyday setting.

**Color proof status:** The live room scene and these files cannot prove eye-matched color. There was no neutral/color chart or calibrated display, and the camera/video source color metadata is incomplete or inconsistent. Absolute color accuracy remains unverified; next field comparison needs a ColorChecker or known neutral target in stable lighting.

## Iteration 9 — Video ISP Off, FPS Menu, and 4:3 Encoder Limits (2027-01-01)

**Build:** TinyCam `0.9.23` (`versionCode=99`) is installed on the vivo V2116. Camera2 result logs report `EDGE_MODE_OFF (0)` and `NOISE_REDUCTION_MODE_OFF (0)` in both photo and video mode. Recording uses the same repeating Camera2 request, so the video feed receives both OFF requests.

**UI:** Added a video-only FPS menu from the fixed rates advertised by the camera: `10`, `15`, `20`, and `30 fps`. Selecting a rate saves it and reopens the camera. Increased the viewfinder top margin from `56dp` to `64dp` to leave a visible gap below the top controls; the 30 fps video-mode screenshot shows the preview clear of the white-balance pill.

**4:3 Camera2 input:** Camera2 session preflight accepted `3264x2448` at `30 fps`, and `4608x3456` at `20 fps`, while keeping the still JPEG reader at `4608x3456`. The video encoder is the bottleneck: HEVC output-format logs and ffprobe both show `1440x1920` before orientation metadata, about `2.76 MP`, at both tested rates. The 30 fps clip averaged `49.98 Mb/s`; the 20 fps clip averaged `51.28 Mb/s`. The still JPEG is `4608x3456`, about `15.93 MP`, or `5.76x` as many pixels as the encoded video frame.

**H.264 check:** The temporary H.264 build `0.9.21` recorded a `1440x1920`, `20 fps` clip at about `61.7 Mb/s`. The AVC encoder advertises a `168.75 Mb/s` bitrate ceiling, versus HEVC's `50 Mb/s`. At 30 fps its size-rate checks did not advertise any larger tested 4:3 frame in either orientation; at 20 fps they did not advertise a larger portrait frame. Both short clips came from an uncontrolled room scene and were not a matched perceptual-quality A/B; bitrate alone does not prove H.264 looks better.

**Red-team decision:** Keep HEVC as the app default for compression efficiency. Keep the largest Camera2 4:3 input selection, but document that it does not raise the encoded resolution on this phone. Do not advertise 8 MP or 16 MP video until an encoder accepts and produces those dimensions. The existing `NOISE_REDUCTION_MODE_OFF` setting makes grain more visible; this costs bitrate and contributes to video looking rougher than a still JPEG.

**Color status:** The short video remains SDR BT.709 limited range. No ColorChecker or calibrated display was used, so the test does not prove the video matches the still's color or human vision.

## Next Hypotheses
- Sweep `gamut_threshold` and `abney_fix` to address the remaining hue-max gate miss.
- Compare inverse-CCT (mired) interpolated factory DNG `ForwardMatrix1/2 -> Bradford D50->D65 -> Linear Rec.709` against MediaTek's runtime `COLOR_CORRECTION_TRANSFORM`.
- Shoot a neutral card and saturated color targets under ambient, flash, daylight lock, and AUTO WB to validate flash color bias, saturation retention, and the RAW gamma field result.
- Validate the video LUT against a color target from the same Camera2 feed and compare it with identity before any retune.
- Resolve the V2116 HAL JPEG ICC/EXIF disagreement and unknown SurfaceTexture dataspace with color targets before changing transfer or primaries.
- Check whether a landscape-native HEVC output plus correct orientation metadata can produce a larger 4:3 stream; do not upscale the encoded frame.
- Test a longer 50 Mb/s clip for thermal stability and frame drops.

## Iteration 10 — FPS Control Removal and Transfer-Aware Field A/B (2027-01-01)

**Build/UI:** TinyCam `0.9.25` (`versionCode=101`) built and installed on the vivo V2116. Removed the video-mode FPS pill and popup. Recording now selects 30 fps when advertised, with the camera's highest fixed rate as fallback. The video mode screenshot confirms the remaining top controls and record shutter render without an FPS button.

**Repeated field captures:** With WB locked to 5600K and flash off, captured two stills and two short videos with the same indoor framing. Both stills were `4608x3456`, `1/50 s`, ISO `7173`; the repeated still metrics were `Y' p50=0.338/0.339`, `Y' p99=0.659/0.659`, `R'/G'=1.08`, `B'/G'=1.01`, and median encoded saturation `0.137/0.138`. The videos were HEVC `1440x1920`, 3.74 s and 4.55 s, around `50.4–50.6 Mb/s`, with BT.709 primaries/transfer/matrix and limited range. Their encoded-domain `Y' p50` was `0.265/0.266`, and `Y' p99=0.625` in both clips.

**Transfer-aware comparison:** The audit decodes JPEG samples with the sRGB EOTF and video samples with the BT.709/SMPTE 170M EOTF before comparing midtones. Pair one gave `Y50=0.138` still vs `0.139` video, `R/G 1.143 -> 1.109 (-0.044 EV)`, and `B/G 1.045 -> 1.013 (-0.045 EV)`. Pair two gave `Y50=0.139 -> 0.139`, `R/G 1.148 -> 1.114 (-0.043 EV)`, and `B/G 1.048 -> 1.015 (-0.046 EV)`. The much lower encoded `Y'` values in video are expected from the sRGB-to-BT.709 transfer conversion; decoded midtone light is nearly matched.

**Math/red-team result:** A 65,537-sample shader-equation audit is monotonic and round-trips linear light with maximum error `3.33e-16`. The largest encoded-code shift vs passthrough is `0.0619` (`15.79` 8-bit codes); this is intentional because the output is BT.709-tagged. The existing 33³ LUT still has `0` negative Jacobians and `0` inverted tetrahedra. No creative LUT or scene-specific white-balance correction was applied: the pair color-balance differences are repeatable but not an accuracy reference.

**Metadata limitation:** The still JPEGs report EXIF sRGB but embed a Display P3 ICC profile; the video is explicitly BT.709 limited-range. The paired scene has no neutral card or ColorChecker, so the small linear R/G and B/G offsets cannot determine which primaries or white balance better match the real scene. Keep the byte-preserving HAL JPEG and existing video transfer bridge until a chart capture resolves the JPEG profile conflict and absolute color error.

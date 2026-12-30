# Gemini Web Red-Team Research Prompt: Natural Color on Android Camera2 (`tiny-cam`)

> **Usage:** Paste into Gemini Web (Task mode / high thinking, 10-min abort cap). Contains only public Android Camera2 + color-science questions (zero personal photos or private data).

---

I am building a minimal, fast Android camera app (`Camera2` + `OpenGL ES 3.0`) targeting natural, true-to-eye color on a MediaTek Helio G96 (`mt6781`, ARM Mali-G57 MC2) phone with a `FULL` Camera2 back sensor (`10-bit RAW_SENSOR`, `BGGR`, `whiteLevel=1023`, `blackLevel=64`, full factory DNG `ForwardMatrix1/2` for D65 and Standard Light A, plus `TONEMAP_MODE_CONTRAST_CURVE` support).

Please run a rigorous, math-first literature & adversarial review covering these 5 open questions:

1. **Dual-Illuminant DNG `ForwardMatrix1/2` vs Runtime HAL `COLOR_CORRECTION_TRANSFORM`:**
   - When developing Android `RAW_SENSOR` to scene-linear Rec.709 / Display-P3, is inverse-CCT (mired) interpolated `ForwardMatrix1/2` -> Bradford `D50->D65` -> `Rec.709` strictly more accurate and consistent across mixed LED/tungsten lighting than trusting `CaptureResult.COLOR_CORRECTION_TRANSFORM`?
   - How should I estimate correlated color temperature (CCT) cleanly from `CaptureResult.COLOR_CORRECTION_GAINS` (no external spectrometer) using Robertson/McCamy or DNG `ColorMatrix1/2` fixed-point iteration?

2. **Bounded 10-bit `RAW_SENSOR` DRT vs Unbounded Log DRT:**
   - For bounded `[0..1]` linear sensor data (959 codes above black), what is the mathematically optimal white-normalized Michaelis-Menten / OpenDRT tonescale (avoiding the grey `0.80` cap at `x=1.0` while keeping zero inverted 6-simplex tetrahedra on 33^3 lattices)?
   - Should optical veiling-flare compensation (`fl = 0.007..0.012`) sit before or after `surround_gamma` (`1.00..1.18`), and how does it interact with Hellwig 2022 Helmholtz-Kohlrausch (`J_HK`) and CIECAM16-UCS?

3. **`TONEMAP_MODE_CONTRAST_CURVE` Video ISP Neutralization:**
   - On MediaTek Camera2 HALs, does setting `TONEMAP_MODE_CONTRAST_CURVE` with a gentle gamma/log-like curve reliably bypass vendor auto-contrast and oversaturation before my `GL_RGBA16F` 4-fetch tetrahedral 33^3 `.cube` LUT runs?
   - What curve shape protects 8-bit `yuv420p` Rec.709 video shadows from banding while staying natural?

4. **Display-P3 OLED vs sRGB Output Management:**
   - On Android wide-gamut OLED displays, when writing `JPEG` and `HEVC` (`bt709`), what are the exact `ColorSpace.Named` / ICC profile / MediaFormat pitfalls that cause photos and videos from the same app to render with mismatched saturation?

5. **Photo <-> Video <-> DJI Action 4 `v5.1` Cross-Camera Matching:**
   - Give concrete, minimal GLSL-safe acceptance tests to prove that a phone `RAW_SENSOR` photo, an ISP `HEVC` video frame, and a `v5.1` D-Log M frame agree perceptually on neutral grey, skin tones (hue angle), foliage, and sky.

Please structure the answer with exact equations, concrete GLSL/Kotlin constants where relevant, and a clear "falsified / do not use" list for common camera-app color myths.

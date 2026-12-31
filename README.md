<div align="center">
  <img src="docs/icon.svg" width="84" height="84" alt="tiny-color icon" />
  <h1>tiny-color</h1>
  <p><b>True-to-eye color science research, math audits, LUT generators, and DaVinci Resolve / Android outputs for DJI Osmo Action 4 (D-Log M) and tiny-cam.</b></p>
  <blockquote>0 inverted tetrahedra, 1.11e-16 neutral drift, and zero arguments about whether the sky is "supposed to look cyan."</blockquote>
</div>

## Structure

- `dlogm/`: certified `v5.1` DJI Osmo Action 4 D-Log M pipeline (70-iteration adversarial research)
  - `generate_dlogm_luts.py`: pure Python (`numpy`, `scipy`, `colour-science`) generator, reverse-engineer, bracket calibrator, and math auditor
  - `CBP_Action4_DLogM_v51.dctl`: single-node native DaVinci Resolve DCTL (`Exposure EV`, `Surround Gamma`, `Input Range`, `Output EOTF`, zero quantization)
  - `research/dlogm_true_to_eye_20iter_handoff.md`: full 70-iteration formal proof & falsification report
  - `research/local_agent_improvement_guide.md`: local agent workflow & verification guide
- `tiny-cam/`: natural-color research workspace for Android `Camera2` (`RAW_SENSOR` + ISP `HEVC` video)
  - `README.md`: 3 research tracks, Camera2 hardware baseline, hard acceptance gates, 8-iteration roadmap
  - `EXPERIMENTS.md`: iteration log (starting with Iteration 0 baseline)
  - `audit_tinycam_color.py`: automated audit suite (`--audit-video-lut`, `--audit-raw-drt`, `--audit-dng-matrices`, `--audit-media`)
  - `gemini_web_redteam_prompt.md`: public red-team research prompt
  - `luts/cbp_natural_android_srgb_33.cube`: `33³` Android sRGB tetrahedral LUT (`0` inverted 6-simplex tetrahedra, `1.11e-16` neutral drift)

*(Why did the colorist go to therapy? Too much unresolved tension in the shadows.)*

## Downloads (Releases)

Large `65³` `.cube` LUTs are published on **GitHub Releases** (instead of committed into Git history):
- `CBP_Action4_DLogM_Natural_v51.cube` (`65³` Rec.709 / BT.1886 Dim surround)
- `CBP_Action4_DLogM_IDT_DWG_v51.cube` (`65³` DaVinci Wide Gamut / Intermediate IDT)
- `CBP_Action4_DLogM_v51.dctl` (native Resolve DCTL)
- `cbp_natural_android_srgb_33.cube` (`33³` Android sRGB)

## Quickstart

```bash
pip install numpy scipy colour-science

# Run tiny-cam natural-color baseline audit
python tiny-cam/audit_tinycam_color.py --all

# Regenerate & verify DJI Action 4 v5.1 D-Log M LUTs
python dlogm/generate_dlogm_luts.py --model luttie --verify --audit-math
```

## License

MIT

#!/usr/bin/env python3
"""Quantitative natural-color audit suite for tiny-cam (Tracks A, B, and C).

Uses numpy, scipy, colour-science, and ffmpeg/ffprobe (no Pillow dependency).
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import warnings
from datetime import datetime
from pathlib import Path

import colour
from colour.appearance import (
    VIEWING_CONDITIONS_CAM16,
    VIEWING_CONDITIONS_HELLWIG2022,
    XYZ_to_CAM16,
    XYZ_to_Hellwig2022,
)
from colour.models import RGB_to_XYZ, XYZ_to_RGB, eotf_sRGB
import numpy as np

warnings.filterwarnings("ignore", category=colour.utilities.ColourUsageWarning)

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_LUT = REPO_ROOT / "luts" / "cbp_natural_android_srgb_33.cube"

D65_XY = np.array([0.3127, 0.3290], dtype=np.float64)
D65_XYZ_100 = colour.xy_to_XYZ(D65_XY) * 100.0
D50_XYZ_1 = colour.xy_to_XYZ(np.array([0.3457, 0.3585], dtype=np.float64))
D65_XYZ_1 = colour.xy_to_XYZ(D65_XY)

# vivo V2116 Camera 0 factory DNG matrices (from dumpsys media.camera)
FM1_D65 = np.array([
    [44115, 12782, 6293],
    [18100, 53622, -6187],
    [1419, -15234, 67896],
], dtype=np.float64) / 65536.0

FM2_A = np.array([
    [37650, 12059, 13481],
    [12702, 48849, 3984],
    [-950, -34648, 89680],
], dtype=np.float64) / 65536.0

# 24 ColorChecker Classic sRGB patches (linearized for reference scene evaluation)
CC24_SRGB = np.array([
    [0.451, 0.322, 0.267], [0.761, 0.588, 0.510], [0.384, 0.478, 0.616], [0.341, 0.424, 0.263],
    [0.522, 0.502, 0.694], [0.404, 0.741, 0.667], [0.839, 0.494, 0.173], [0.314, 0.357, 0.651],
    [0.757, 0.353, 0.388], [0.369, 0.235, 0.424], [0.616, 0.737, 0.251], [0.878, 0.639, 0.180],
    [0.220, 0.239, 0.588], [0.275, 0.580, 0.286], [0.686, 0.212, 0.235], [0.906, 0.780, 0.122],
    [0.733, 0.337, 0.584], [0.031, 0.522, 0.631], [0.953, 0.953, 0.949], [0.784, 0.784, 0.784],
    [0.627, 0.627, 0.627], [0.478, 0.478, 0.478], [0.333, 0.333, 0.333], [0.204, 0.204, 0.204],
], dtype=np.float64)

M_V5_ABNEY_CONVEX = np.array([
    [0.94, 0.04, 0.02],
    [0.08, 0.84, 0.08],
    [0.00, 0.12, 0.88],
], dtype=np.float64)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055)


def check_lattice_geometry(lut: np.ndarray) -> tuple[int, int, float, int, int]:
    """Returns (neg_jac, total_jac, min_det, inv_tets, total_tets) for lut[b,g,r,rgb]."""
    n = lut.shape[0]
    dr = lut[:-1, :-1, 1:] - lut[:-1, :-1, :-1]
    dg = lut[:-1, 1:, :-1] - lut[:-1, :-1, :-1]
    db = lut[1:, :-1, :-1] - lut[:-1, :-1, :-1]
    jac = np.stack([dr, dg, db], axis=-1)
    det = np.linalg.det(jac)
    neg_jac = int((det <= 0.0).sum())
    min_det = float(det.min())

    idx = np.linspace(0.0, 1.0, n)
    id_grid = np.stack(np.meshgrid(idx, idx, idx, indexing="ij")[::-1], axis=-1)
    verts = {
        "000": lut[:-1, :-1, :-1], "100": lut[:-1, :-1, 1:],
        "010": lut[:-1, 1:, :-1],  "110": lut[:-1, 1:, 1:],
        "001": lut[1:, :-1, :-1],  "101": lut[1:, :-1, 1:],
        "011": lut[1:, 1:, :-1],   "111": lut[1:, 1:, 1:],
    }
    tets = [
        ("000", "100", "110", "111"),
        ("000", "100", "101", "111"),
        ("000", "001", "101", "111"),
        ("000", "001", "011", "111"),
        ("000", "010", "011", "111"),
        ("000", "010", "110", "111"),
    ]
    inv_tets = 0
    total_tets = 0
    for a, b, c, d in tets:
        e1 = verts[b] - verts[a]
        e2 = verts[c] - verts[a]
        e3 = verts[d] - verts[a]
        vol = np.sum(np.cross(e1, e2) * e3, axis=-1)

        def idv(k: str) -> np.ndarray:
            bi, gi, ri = int(k[2]), int(k[1]), int(k[0])
            return id_grid[bi:n - 1 + bi, gi:n - 1 + gi, ri:n - 1 + ri]

        ie1 = idv(b) - idv(a)
        ie2 = idv(c) - idv(a)
        ie3 = idv(d) - idv(a)
        sgn = np.sign(np.sum(np.cross(ie1, ie2) * ie3, axis=-1))[0, 0, 0]
        inv_tets += int((vol * sgn <= 0.0).sum())
        total_tets += int(vol.size)
    return neg_jac, int(det.size), min_det, inv_tets, total_tets


def render_raw_drt_v096(
    rgb_in: np.ndarray,
    w_norm: float = 1.80,
    contrast: float = 1.18,
    mid_in: float = 0.18,
    mid_out: float = 0.20,
    flare: float = 0.010,
    surround_gamma: float = 1.18,
    encode_srgb_out: bool = False,
) -> np.ndarray:
    """Exact NumPy mirror of RawGpuDeveloper.kt v0.9.6 bounded v5.1 DRT."""
    rgb = np.maximum(rgb_in, 0.0).astype(np.float64)

    # Stage 1: C1 asymptotic ACES gamut guard (threshold=0.90, power=1.5)
    ach = np.max(rgb, axis=-1, keepdims=True)
    ach_safe = np.maximum(ach, 1e-6)
    dist = (ach - rgb) / ach_safe
    gt, gscale = 0.90, 0.10
    gx = np.maximum(dist - gt, 0.0) / gscale
    gcomp = gt + gscale * gx / np.power(1.0 + np.power(gx, 1.5), 1.0 / 1.5)
    dist = np.where(dist >= gt, gcomp, dist)
    rgb = np.maximum(ach - dist * ach_safe, 0.0)

    # Stage 2: C-infinity neutral-preserving L6 smooth norm
    max_c = np.max(rgb, axis=-1, keepdims=True)
    u = np.clip(rgb / np.maximum(max_c, 1e-7), 0.0, 1.0)
    mean_p = np.mean(np.power(u, 6.0), axis=-1, keepdims=True)
    n_p = max_c * np.where(mean_p > 0.0, np.power(np.maximum(mean_p, 1e-30), 1.0 / 6.0), 0.0)

    # Stage 3: Bounded white-normalized Michaelis-Menten tonescale
    wc = w_norm ** contrast
    mc = mid_in ** contrast
    k = (mc * wc * (1.0 - mid_out)) / max(mid_out * wc - mc, 1e-4)
    s = (wc + k) / wc
    np_c = np.where(n_p > 0.0, np.power(np.maximum(n_p, 1e-30), contrast), 0.0)
    t_n = np.minimum(1.0, s * np_c / (np_c + k))

    # Stage 4: Highlight-weighted convex Abney counter-matrix + Hunt sat + cubic bleach
    r_rel = np.where(n_p > 1e-7, rgb / np.maximum(n_p, 1e-7), 1.0)
    w_ab = 0.15 * t_n * t_n
    r_ab = np.einsum("ij,...j->...i", M_V5_ABNEY_CONVEX, r_rel)
    r_rel = r_rel * (1.0 - w_ab) + r_ab * w_ab

    w_bleach = 0.72 * (t_n ** 3)
    s_pow = 1.0 + 0.12 * (1.0 - t_n)
    r_sat = np.power(np.maximum(r_rel, 1e-7), s_pow)
    s_max = np.maximum(np.max(r_sat, axis=-1, keepdims=True), 1e-7)
    q = r_sat / s_max
    q_mean = np.mean(np.power(q, 6.0), axis=-1, keepdims=True)
    s_norm = np.maximum(s_max * np.power(np.maximum(q_mean, 1e-30), 1.0 / 6.0), 1e-7)
    raw_disp = t_n * ((r_sat / s_norm) * (1.0 - w_bleach) + w_bleach)

    # Stage 5: C2 headroom soft-ceiling above t_n
    headroom = np.maximum(1.0 - t_n, 1e-7)
    u_hi = np.maximum(raw_disp - t_n, 0.0) / headroom
    comp_above = headroom * u_hi / np.power(1.0 + np.power(u_hi, 4.0), 0.25)
    disp = np.clip(np.where(raw_disp >= t_n, t_n + comp_above, raw_disp), 0.0, 1.0)

    # Stage 5b: Optical veiling-flare toe + peak re-norm
    disp = np.clip((disp * disp) / (disp + flare) * (1.0 + flare), 0.0, 1.0)

    # Stage 6: Surround gamma (display linear)
    disp = np.power(np.maximum(disp, 0.0), surround_gamma)
    return linear_to_srgb(disp) if encode_srgb_out else disp


def cam16_ucs(xyz_100: np.ndarray, l_a: float, surround_name: str) -> tuple[np.ndarray, np.ndarray]:
    vc = VIEWING_CONDITIONS_CAM16[surround_name]
    cam = XYZ_to_CAM16(xyz_100, D65_XYZ_100, l_a, 20.0, vc)
    jmh = np.stack([cam.J, cam.M, cam.h], axis=-1)
    ucs = colour.JMh_CAM16_to_CAM16UCS(jmh)
    return ucs, cam.h


def audit_video_lut(path: Path) -> None:
    vals = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith(("#", "TITLE", "LUT_", "DOMAIN_")):
                continue
            vals.append([float(x) for x in s.split()[:3]])
    n = round(len(vals) ** (1.0 / 3.0))
    lut = np.array(vals, dtype=np.float64).reshape(n, n, n, 3)
    diag = np.array([lut[i, i, i] for i in range(n)])
    drift = float(np.max(np.abs(diag - diag.mean(axis=1, keepdims=True))))
    neg_jac, tot_jac, min_det, inv_tets, tot_tets = check_lattice_geometry(lut)

    print(f"=== TRACK B: VIDEO LUT AUDIT ({path.name}, {n}^3) ===")
    print(f"Range: {lut.min():.6f} .. {lut.max():.6f}")
    print(f"Neutral axis drift: {drift:.6e} ({drift * 255.0:.3f} LSB)")
    print(f"Finite-diff Jacobian: neg={neg_jac}/{tot_jac}, min_det={min_det:.6e}")
    print(f"6-simplex inverted tetrahedra: {inv_tets}/{tot_tets}")
    idx = np.linspace(0.0, 1.0, n)
    print("Neutral curve sample (in -> out Y):")
    for i in [0, 4, 8, 12, 16, 20, 24, 28, 32]:
        print(f"  {idx[i]:.4f} -> {diag[i, 0]:.4f}")
    print()


def _eotf_smpte170m(encoded: np.ndarray) -> np.ndarray:
    """Inverse of the BT.709 / SMPTE 170M SDR OETF used by the video encoder."""
    x = np.clip(encoded, 0.0, 1.0)
    return np.where(x < 0.081, x / 4.5, np.power((x + 0.099) / 1.099, 1.0 / 0.45))


def audit_video_transfer_bridge() -> None:
    """Red-team the shader's sRGB EOTF -> SMPTE 170M OETF bridge over a dense ramp."""
    srgb = np.linspace(0.0, 1.0, 65_537, dtype=np.float64)
    linear = eotf_sRGB(srgb)
    video = np.where(linear < 0.018, 4.5 * linear, 1.099 * np.power(linear, 0.45) - 0.099)
    recovered = _eotf_smpte170m(video)
    linear_error = float(np.max(np.abs(recovered - linear)))
    code_delta = float(np.max(np.abs(video - srgb)))
    monotonic = bool(np.all(np.diff(video) >= 0.0))
    print("=== TRACK B: SDR TRANSFER BRIDGE AUDIT (sRGB -> SMPTE 170M / BT.709) ===")
    print(f"Samples: {srgb.size} | monotonic: {monotonic} | round-trip linear max error: {linear_error:.3e}")
    print(f"Largest encoded-code change vs passthrough: {code_delta:.4f} ({code_delta * 255.0:.2f} 8-bit codes)")
    print("A code-value change is expected: the bridge preserves linear light, not the source transfer code.\n")


def audit_raw_drt() -> None:
    print("=== TRACK A: RAW DRT v0.9.6 AUDIT (bounded v5.1, c=1.18, fl=0.010, sg=1.18) ===")
    cc_lin = eotf_sRGB(CC24_SRGB)
    cc_xyz_ref = RGB_to_XYZ(cc_lin, "sRGB") * 100.0
    ucs_ref, h_ref = cam16_ucs(cc_xyz_ref, 1000.0, "Average")

    vc_h_ref = VIEWING_CONDITIONS_HELLWIG2022["Average"]
    hell_ref = XYZ_to_Hellwig2022(cc_xyz_ref, D65_XYZ_100, 1000.0, 20.0, vc_h_ref)

    grid = np.linspace(0.0, 1.0, 33)
    rr, gg, bb = np.meshgrid(grid, grid, grid, indexing="ij")
    cube_in = np.stack([bb, gg, rr], axis=-1) # [b,g,r,rgb] placeholder corrected below
    b_g, g_g, r_g = np.meshgrid(grid, grid, grid, indexing="ij")
    cube_in = np.stack([r_g, g_g, b_g], axis=-1)

    for w_norm in (1.40, 1.80, 2.40):
        cube_out = render_raw_drt_v096(cube_in, w_norm=w_norm, encode_srgb_out=True)
        diag = np.array([cube_out[i, i, i] for i in range(33)])
        drift = float(np.max(np.abs(diag - diag.mean(axis=1, keepdims=True))))
        neg_jac, tot_jac, min_det, inv_tets, tot_tets = check_lattice_geometry(cube_out)

        disp_lin = render_raw_drt_v096(cc_lin, w_norm=w_norm, encode_srgb_out=False)
        disp_xyz = RGB_to_XYZ(disp_lin, "sRGB") * 100.0
        ucs_dim, _ = cam16_ucs(disp_xyz, 20.0, "Dim")
        ucs_bri, _ = cam16_ucs(disp_xyz, 80.0, "Average")
        d_dim = float(np.mean(np.linalg.norm(ucs_dim - ucs_ref, axis=-1)))
        d_bri = float(np.mean(np.linalg.norm(ucs_bri - ucs_ref, axis=-1)))

        hell_bri = XYZ_to_Hellwig2022(disp_xyz, D65_XYZ_100, 80.0, 20.0, VIEWING_CONDITIONS_HELLWIG2022["Average"])
        j_hk_mae = float(np.mean(np.abs(hell_bri.J_HK - hell_ref.J_HK)))

        # +0..+3 EV CAM16 hue drift across 18 chromatic patches
        h_diffs = []
        for ev in (0.0, 1.0, 2.0, 3.0):
            ev_lin = render_raw_drt_v096(cc_lin[:18] * (2.0 ** ev), w_norm=w_norm, encode_srgb_out=False)
            ev_xyz = RGB_to_XYZ(ev_lin, "sRGB") * 100.0
            _, h_ev = cam16_ucs(ev_xyz, 80.0, "Average")
            diff = np.abs(((h_ev - h_ref[:18]) + 180.0) % 360.0 - 180.0)
            h_diffs.append(diff)
        h_all = np.concatenate(h_diffs)
        print(
            f"W={w_norm:.2f}: drift={drift:.2e} | negJac={neg_jac}/{tot_jac} (min={min_det:.2e}) "
            f"| invTet={inv_tets}/{tot_tets} | CAM16-UCS dim={d_dim:.2f} bright={d_bri:.2f} "
            f"| J_HK_MAE={j_hk_mae:.2f} | hue(+0..+3EV) mean={h_all.mean():.2f}deg max={h_all.max():.2f}deg"
        )
    print()


def audit_dng_matrices() -> None:
    print("=== TRACK A: VIVO V2116 CAMERA 0 DNG FORWARD MATRIX AUDIT ===")
    m_cat = colour.adaptation.matrix_chromatic_adaptation_VonKries(D50_XYZ_1, D65_XYZ_1, transform="Bradford")
    m_xyz_to_709 = colour.models.RGB_COLOURSPACE_BT709.matrix_XYZ_to_RGB

    inv_a, inv_d65 = 1.0 / 2856.0, 1.0 / 6504.0
    for label, cct in (("D65 (6504K)", 6504.0), ("Mixed LED (4100K)", 4100.0), ("Tungsten A (2856K)", 2856.0)):
        t = np.clip((1.0 / cct - inv_d65) / (inv_a - inv_d65), 0.0, 1.0)
        fm = (1.0 - t) * FM1_D65 + t * FM2_A
        m_rec709 = m_xyz_to_709 @ m_cat @ fm
        row_sums = m_rec709.sum(axis=1)
        cond = float(np.linalg.cond(m_rec709))
        print(f"{label:20s} (t_mired={t:.3f}): D50_colsum={fm.sum(axis=1).round(4).tolist()} | Rec709_rowsum={row_sums.round(4).tolist()} | cond={cond:.2f}")
    print()


def _load_rgb(path: str, is_video: bool = False) -> tuple[int, int, np.ndarray]:
    cmd = ["ffmpeg", "-v", "error"]
    if is_video:
        cmd += ["-ss", "1"]
    cmd += ["-i", path, "-frames:v", "1", "-vf", "scale=600:-2", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    pr = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", path]
    ).decode().strip().split(",")
    raw = subprocess.check_output(cmd)
    return int(pr[0]), int(pr[1]), np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.float32) / 255.0


def _extract_ts_key(filename: str) -> str:
    """Extracts 'YYYYMMDD_HHMMSS' from TC_RAW_YYYYMMDD_HHMMSS_SSS.jpg / TC_YYYYMMDD_HHMMSS_SSS.mp4."""
    base = os.path.basename(filename)
    if base.startswith("TC_RAW_"):
        return base[7:22]
    if base.startswith("TC_"):
        return base[3:18]
    return ""


def _capture_time(filename: str) -> datetime | None:
    key = _extract_ts_key(filename)
    try:
        return datetime.strptime(key, "%Y%m%d_%H%M%S") if key else None
    except ValueError:
        return None


def _linear_color_stats(encoded: np.ndarray, transfer: str) -> tuple[float, float, float, float]:
    if transfer == "sRGB":
        linear = eotf_sRGB(np.clip(encoded, 0.0, 1.0))
    else:
        linear = _eotf_smpte170m(encoded)
    y = 0.2126 * linear[:, 0] + 0.7152 * linear[:, 1] + 0.0722 * linear[:, 2]
    valid = (y >= 0.02) & (y <= 0.80) & (np.max(encoded, axis=1) < 0.98)
    if not np.any(valid):
        return float("nan"), float("nan"), float("nan"), 0.0
    mid = linear[valid]
    rg = float(np.median(mid[:, 0] / np.maximum(mid[:, 1], 1e-6)))
    bg = float(np.median(mid[:, 2] / np.maximum(mid[:, 1], 1e-6)))
    y50 = float(np.median(y[valid]))
    return rg, bg, y50, float(valid.mean() * 100.0)


def audit_photo_video_pairs(media_dir: Path, since: str | None = None) -> None:
    """Pair each video with its nearest still and compare linearized midtone chroma."""
    photos = sorted(set(
        glob.glob(str(media_dir / "TC_*.jpg")) +
        glob.glob(str(media_dir / "TC_RAW_*.jpg"))
    ))
    videos = [p for p in sorted(glob.glob(str(media_dir / "TC_*.mp4"))) if os.path.getsize(p) > 0]
    if since:
        since_key = since.replace("-", "").replace(":", "").replace(" ", "_")[:15]
        photos = [p for p in photos if _extract_ts_key(p) > since_key]
        videos = [p for p in videos if _extract_ts_key(p) > since_key]
    if not photos or not videos:
        print("No photo/video pairs available for comparison.\n")
        return

    print("=== TRACK C: PAIRED STILL / VIDEO COLOR CONSISTENCY ===")
    print("JPEG uses an sRGB EOTF assumption; video is decoded with its BT.709 transfer metadata.")
    print("Ratios are exposure-normalized midtone chroma diagnostics, not color-chart accuracy.\n")
    photo_times = [(p, _capture_time(p)) for p in photos]
    for video_path in videos:
        video_time = _capture_time(video_path)
        candidates = [(p, t) for p, t in photo_times if t is not None and video_time is not None]
        if not candidates:
            continue
        photo_path, photo_time = min(candidates, key=lambda item: abs((item[1] - video_time).total_seconds()))
        gap_s = abs((photo_time - video_time).total_seconds())
        _, _, photo_rgb = _load_rgb(photo_path, False)
        _, _, video_rgb = _load_rgb(video_path, True)
        p_rg, p_bg, p_y50, p_coverage = _linear_color_stats(photo_rgb, "sRGB")
        v_rg, v_bg, v_y50, v_coverage = _linear_color_stats(video_rgb, "BT.709")
        d_rg = float(np.log2(v_rg / p_rg)) if p_rg > 0.0 and v_rg > 0.0 else float("nan")
        d_bg = float(np.log2(v_bg / p_bg)) if p_bg > 0.0 and v_bg > 0.0 else float("nan")
        print(f"Video {os.path.basename(video_path)} <-> still {os.path.basename(photo_path)} ({gap_s:.1f}s apart)")
        print(f"  linear midtone R/G: {p_rg:.3f} -> {v_rg:.3f} ({d_rg:+.3f} EV); B/G: {p_bg:.3f} -> {v_bg:.3f} ({d_bg:+.3f} EV)")
        print(f"  linear midtone Y50: {p_y50:.3f} -> {v_y50:.3f}; selected pixels: {p_coverage:.1f}% -> {v_coverage:.1f}%")
    print()


def audit_media_dir(media_dir: Path, since: str | None = None) -> None:
    label = f"{media_dir}, since>{since}" if since else str(media_dir)
    print(f"=== TRACK C: FIELD MEDIA AUDIT ({label}) ===")
    # TinyCam now saves HAL JPEGs as TC_*.jpg (not TC_RAW_*.jpg).
    photos = sorted(set(
        glob.glob(str(media_dir / "TC_*.jpg")) +
        glob.glob(str(media_dir / "TC_RAW_*.jpg"))
    ))
    videos = [p for p in sorted(glob.glob(str(media_dir / "TC_*.mp4"))) if os.path.getsize(p) > 0]
    if since:
        since_key = since.replace("-", "").replace(":", "").replace(" ", "_")[:15]
        photos = [p for p in photos if _extract_ts_key(p) > since_key]
        videos = [p for p in videos if _extract_ts_key(p) > since_key]
    if not photos and not videos:
        print("No new TC_*.jpg or TC_*.mp4 files found.")
        return

    print("Percentiles, clip/black fractions, ratios, and saturation below use encoded RGB code values (Y'), not linear luminance.")
    print(f"{'File':32s} {'Size':>9s} {'Yp01':>5s} {'Yp50':>5s} {'Yp99':>5s} {'clip%':>6s} {'blk%':>6s} {'R/G':>5s} {'B/G':>5s} {'sat50':>6s}")
    for path in photos:
        w, h, arr = _load_rgb(path, False)
        y_prime = 0.2126 * arr[:, 0] + 0.7152 * arr[:, 1] + 0.0722 * arr[:, 2]
        p01, p50, p99 = np.percentile(y_prime, [1, 50, 99])
        clip = (np.max(arr, axis=1) >= 0.992).mean() * 100
        blk = (np.min(arr, axis=1) <= 0.012).mean() * 100
        rg = arr[:, 0].mean() / max(arr[:, 1].mean(), 1e-6)
        bg = arr[:, 2].mean() / max(arr[:, 1].mean(), 1e-6)
        mx = np.max(arr, axis=1)
        mn = np.min(arr, axis=1)
        s50 = float(np.median(np.where(mx > 0.02, (mx - mn) / np.maximum(mx, 1e-6), 0.0)))
        print(f"{os.path.basename(path):32s} {w}x{h} {p01:5.3f} {p50:5.3f} {p99:5.3f} {clip:5.2f}% {blk:5.2f}% {rg:5.2f} {bg:5.2f} {s50:6.3f}")

    for vpath in videos:
        w, h, arr = _load_rgb(vpath, True)
        y_prime = 0.2126 * arr[:, 0] + 0.7152 * arr[:, 1] + 0.0722 * arr[:, 2]
        p01, p50, p99 = np.percentile(y_prime, [1, 50, 99])
        clip = (np.max(arr, axis=1) >= 0.992).mean() * 100
        blk = (np.min(arr, axis=1) <= 0.012).mean() * 100
        rg = arr[:, 0].mean() / max(arr[:, 1].mean(), 1e-6)
        bg = arr[:, 2].mean() / max(arr[:, 1].mean(), 1e-6)
        mx = np.max(arr, axis=1)
        mn = np.min(arr, axis=1)
        s50 = float(np.median(np.where(mx > 0.02, (mx - mn) / np.maximum(mx, 1e-6), 0.0)))
        print(f"{os.path.basename(vpath):32s} {w}x{h} {p01:5.3f} {p50:5.3f} {p99:5.3f} {clip:5.2f}% {blk:5.2f}% {rg:5.2f} {bg:5.2f} {s50:6.3f}  [VIDEO]")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit tiny-cam natural color pipelines.")
    parser.add_argument("--all", action="store_true", help="Run video LUT, transfer bridge, RAW DRT, and DNG matrix audits.")
    parser.add_argument("--audit-video-lut", action="store_true")
    parser.add_argument("--audit-video-transfer", action="store_true")
    parser.add_argument("--lut-path", type=Path, default=DEFAULT_LUT)
    parser.add_argument("--audit-raw-drt", action="store_true")
    parser.add_argument("--audit-dng-matrices", action="store_true")
    parser.add_argument("--audit-media", type=Path, default=None)
    parser.add_argument("--compare-pairs", action="store_true", help="Compare nearest still/video captures after their transfer functions are decoded.")
    parser.add_argument("--since", type=str, default=None, help="Skip media at or before YYYYMMDD_HHMMSS (or 'YYYY-MM-DD HH:MM:SS').")
    args = parser.parse_args()

    run_any = args.all or args.audit_video_lut or args.audit_video_transfer or args.audit_raw_drt or args.audit_dng_matrices or args.audit_media is not None
    if args.all or args.audit_video_lut or not run_any:
        audit_video_lut(args.lut_path)
    if args.all or args.audit_video_transfer or not run_any:
        audit_video_transfer_bridge()
    if args.all or args.audit_raw_drt or not run_any:
        audit_raw_drt()
    if args.all or args.audit_dng_matrices or not run_any:
        audit_dng_matrices()
    if args.audit_media is not None:
        audit_media_dir(args.audit_media, since=args.since)
        if args.compare_pairs:
            audit_photo_video_pairs(args.audit_media, since=args.since)


if __name__ == "__main__":
    main()

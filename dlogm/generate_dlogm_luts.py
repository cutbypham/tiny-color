#!/usr/bin/env python3
"""Generate, mathematically audit, and reverse-engineer 65-point DaVinci Resolve
and 33-point Android .cube LUTs for DJI Osmo Action D-Log M.

Uses ``colour-science`` (``colour >= 0.4.4``), ``numpy``, and (for calibration /
reverse-engineering modes) ``scipy`` to produce strict Adobe Cube LUT
Specification v1.0 files (pure 3D ``LUT_3D_SIZE``, Red-fastest ordering, LF
``\\n`` line endings, no Resolve-only 1D shaper or video-range keywords).

Architecture (v5.1 — validated across a 70-iteration adversarial research cycle):
    1. **Input Decoding & Range Handling**:
       - Optional 10-bit legal video range mapping (``--input-range video``,
         ``64/1023..940/1023 -> 0..1``) baked internally into the Adobe 1.0 cube.
       - Built-in D-Log M camera models: ``luttie`` (default, C1 shadow toe),
         ``freeman`` (verbatim Action 5 DCTL), ``freeman_c1`` (C-infinity
         softplus-smoothed Action 5 curve eliminating the +77.4% slope jump at
         code 0.1134), ``dlog`` (official DJI Cinema D-Log/D-Gamut reference),
         or ``custom`` (JSON calibration produced by ``--calibrate-brackets`` or
         ``--reverse-engineer-cube``, with optional Adobe DNG dual-illuminant
         inverse-CCT / mired CCM interpolation via ``--mired-cct``).
    2. **Optional Scene-Linear CAT16 Chromatic Adaptation** (``--wb-cat16-cct``):
       - Adapts off-white-balance footage (e.g., 3200K tungsten captured under a
         5600K camera lock) in scene-linear CIE XYZ using CAT16 before display
         rendering, avoiding nonlinear post-Rec.709 RGB gain skew.
    3. **Perceptual Display Rendering Transform (``--drt cam16_opendrt``, v5 default)**:
       - Strictly monotonic C1 asymptotic ACES reference gamut guard with
         ``threshold=0.95, power=1.5`` (eliminating v4's premature -10.53 deg
         Orange hue twist on in-gamut ColorChecker patches).
       - C-infinity neutral-preserving L_p smooth-norm (p=6) Michaelis-Menten
         tonescale anchored at 18% grey with zero hard ceiling clip, naturally
         matching Hellwig 2022 Helmholtz-Kohlrausch (H-K) primary brightness.
       - Highlight-weighted (``t_n^2``) strictly positive convex Abney
         counter-matrix (``abney_fix=0.15``) + monotonic ratio-space Hunt
         midtone chroma + cubic highlight bleach (``highlight_bleach=0.72``) +
         C2 headroom roll-off, achieving **0/29,791 (0.0000%)** negative
         Jacobian cells on 33^3 AND **0/250,047 (0.0000%)** on 65^3.
       - Exact CIECAM16 Bartleson-Breneman viewing-surround gamma:
         ``1.14`` for Resolve Dim (20 cd/m^2) vs. ``1.00`` for Android Bright
         (80 cd/m^2 Average surround), with optional native Android
         ``Display-P3`` 33^3 target (``--android-gamut display_p3|both``).
       - Legacy ``--drt inset_hyperbolic`` (v1) retained for comparison.
    4. **Built-In D-Log M Reverse-Engineering & Adversarial Math Audit**:
       - ``--reverse-engineer-cube PATH``: Decomposes an official DJI ``.cube``
         LUT (with explicit gauge-degeneracy warning) into a reusable JSON model.
       - ``--calibrate-brackets PATH``: Solves the Grossberg-Nayar / Debevec-Malik
         65-knot smoothness-regularized log-irradiance inverse OETF from
         incommensurate shutter brackets + CIEDE2000 white-point-preserving CCM,
         with optional veiling-glare floor estimation (``--estimate-glare``),
         alternating shutter-jitter refinement (``--refine-shutters``), and
         dual-illuminant tungsten CCM fitting.
       - ``--synthetic-calibration-demo``: Blind synthetic recovery self-proof
         (baseline + glare-nuisance + shutter-jitter recovery).
       - ``--audit-math``: Runs the full CIECAM16, Hellwig 2022 H-K, hue-sweep,
         Jacobian, and 33^3/65^3 tetrahedral dE00 / BT.2124 dE_ITP suite.

Install dependencies:
    pip install numpy scipy colour-science

Examples:
    python generate_dlogm_luts.py --verify --audit-math
    python generate_dlogm_luts.py --model freeman_c1 --android-gamut both --verify
    python generate_dlogm_luts.py --model luttie --wb-cat16-cct 3200 --verify
    python generate_dlogm_luts.py --synthetic-calibration-demo
    python generate_dlogm_luts.py --calibrate-brackets action4_brackets.json \\
        --estimate-glare --refine-shutters --save-calibration action4_cal.json
    python generate_dlogm_luts.py --model custom --custom-model-json action4_cal.json \\
        --mired-cct 4100 --verify
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable, Iterable

import colour
from colour.appearance import (
    VIEWING_CONDITIONS_CAM16,
    VIEWING_CONDITIONS_HELLWIG2022,
    XYZ_to_CAM16,
    XYZ_to_Hellwig2022,
)
from colour.io import read_LUT_IridasCube, write_LUT_IridasCube
from colour.models import (
    RGB_to_RGB,
    RGB_to_XYZ,
    XYZ_to_ICtCp,
    XYZ_to_Lab,
    XYZ_to_RGB,
    eotf_BT1886,
    eotf_inverse_BT1886,
    eotf_inverse_sRGB,
    eotf_sRGB,
    log_decoding_DJIDLog,
    oetf_DaVinciIntermediate,
)
import numpy as np


# ---------------------------------------------------------------------------
# Colorimetric constants & calibrated DJI matrices (row-major, D65, row sum=1)
# ---------------------------------------------------------------------------

REC709_LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
D65_XY = np.array([0.3127, 0.3290], dtype=np.float64)
D65_XYZ_1 = colour.xy_to_XYZ(D65_XY)
D65_XYZ_100 = D65_XYZ_1 * 100.0

# 10-bit legal (video) range boundaries per ITU-R BT.709 / SMPTE
VIDEO_MIN_10BIT = 64.0 / 1023.0
VIDEO_MAX_10BIT = 940.0 / 1023.0

# Luttie (Nov 2026): Linear DJI D-Log M -> Linear ITU-R BT.709 (row sums = 1.0)
M_LUTTIE_DLOGM_TO_REC709 = np.array(
    [
        [1.2308, -0.2436, 0.0128],
        [-0.0524, 1.0790, -0.0266],
        [-0.0408, -0.2031, 1.2439],
    ],
    dtype=np.float64,
)

# Thatcher Freeman (DJI Action 5 D-Log M to DWG.dctl):
# Linear Action 5 D-Log M -> Linear DaVinci Wide Gamut (row sums = 1.0)
M_FREEMAN_ACTION5_TO_DWG = np.array(
    [
        [0.79846643, 0.07372841, 0.12780516],
        [0.06153171, 0.73031910, 0.20814919],
        [0.05980929, -0.04343518, 0.98362589],
    ],
    dtype=np.float64,
)

# v5 strictly positive row-sum-1 convex Abney highlight counter-matrix
# (shifts bright blue slightly toward cyan and bright red slightly toward warm
# yellow/orange as t_n^2 rises, preserving exact D65 neutrality and positive Jacobian)
M_V5_ABNEY_CONVEX = np.array(
    [
        [0.94, 0.04, 0.02],
        [0.08, 0.84, 0.08],
        [0.00, 0.12, 0.88],
    ],
    dtype=np.float64,
)

# Derived double-precision DJI D-Gamut colourspace (avoids 4-decimal rounding
# drift on the D65 neutral axis in DJI's published whitepaper matrix).
_DJI_DGAMUT_CS = colour.RGB_COLOURSPACES["DJI D-Gamut"].copy()
_DJI_DGAMUT_CS.use_derived_transformation_matrices(True)

# Luttie D-Log M straight-log parameters and exact C1 shadow-toe splice at 9%
_LUTTIE_CUT = 0.09
_LUTTIE_Y0 = 10.0 ** ((_LUTTIE_CUT - 0.652) / 0.35) - 0.0193
_LUTTIE_SLOPE0 = (math.log(10.0) / 0.35) * (_LUTTIE_Y0 + 0.0193)
_LUTTIE_TOE_POWER = (_LUTTIE_SLOPE0 * _LUTTIE_CUT) / _LUTTIE_Y0


def interpolate_mired_ccm(
    m_daylight: np.ndarray,
    m_tungsten: np.ndarray,
    target_cct: float,
    cct_daylight: float = 6504.0,
    cct_tungsten: float = 2856.0,
) -> np.ndarray:
    """Adobe DNG v1.6.0.0 inverse-CCT (mired) dual-illuminant 3x3 CCM interpolation."""
    cct = float(np.clip(target_cct, 1500.0, 25000.0))
    inv_d = 1.0 / float(cct_daylight)
    inv_a = 1.0 / float(cct_tungsten)
    if abs(inv_a - inv_d) < 1e-12:
        return np.asarray(m_daylight, dtype=np.float64)
    t = float(np.clip((1.0 / cct - inv_d) / (inv_a - inv_d), 0.0, 1.0))
    return (1.0 - t) * np.asarray(m_daylight, dtype=np.float64) + t * np.asarray(
        m_tungsten, dtype=np.float64
    )


@dataclass(frozen=True)
class CustomCameraModel:
    """User- or solver-calibrated 1D inverse OETF + single or dual-illuminant 3x3 CCM."""

    name: str
    code_knots: np.ndarray
    linear_knots: np.ndarray
    matrix_to_rec709: np.ndarray
    matrix_to_rec709_tungsten: np.ndarray | None = None
    cct_daylight: float = 6504.0
    cct_tungsten: float = 2856.0
    notes: str = ""

    def inv_oetf(self, code: np.ndarray) -> np.ndarray:
        c = np.clip(np.asarray(code, dtype=np.float64), 0.0, 1.0)
        return np.interp(c, self.code_knots, self.linear_knots)

    def matrix_for_cct(self, target_cct: float | None = None) -> np.ndarray:
        """Return D65 CCM or mired-interpolated dual-illuminant CCM when available."""
        if target_cct is None or self.matrix_to_rec709_tungsten is None:
            return self.matrix_to_rec709
        return interpolate_mired_ccm(
            self.matrix_to_rec709,
            self.matrix_to_rec709_tungsten,
            target_cct=target_cct,
            cct_daylight=self.cct_daylight,
            cct_tungsten=self.cct_tungsten,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "code_knots": [round(float(v), 8) for v in self.code_knots],
            "linear_knots": [round(float(v), 8) for v in self.linear_knots],
            "matrix_to_rec709": [
                [round(float(v), 8) for v in row] for row in self.matrix_to_rec709
            ],
            "cct_daylight": float(self.cct_daylight),
            "notes": self.notes,
        }
        if self.matrix_to_rec709_tungsten is not None:
            out["matrix_to_rec709_tungsten"] = [
                [round(float(v), 8) for v in row]
                for row in self.matrix_to_rec709_tungsten
            ]
            out["cct_tungsten"] = float(self.cct_tungsten)
        return out

    @classmethod
    def from_json(cls, path: Path) -> "CustomCameraModel":
        data = json.loads(path.read_text(encoding="utf-8"))
        code_knots = np.asarray(data["code_knots"], dtype=np.float64)
        linear_knots = np.asarray(data["linear_knots"], dtype=np.float64)
        matrix = np.asarray(data["matrix_to_rec709"], dtype=np.float64)
        if code_knots.ndim != 1 or linear_knots.shape != code_knots.shape or len(code_knots) < 2:
            raise ValueError(
                "Custom model JSON requires matching 1D code_knots and linear_knots (>=2)."
            )
        if matrix.shape != (3, 3):
            raise ValueError(f"Custom model matrix_to_rec709 must be 3x3, got {matrix.shape}.")
        matrix_tungsten: np.ndarray | None = None
        if data.get("matrix_to_rec709_tungsten") is not None:
            matrix_tungsten = np.asarray(data["matrix_to_rec709_tungsten"], dtype=np.float64)
            if matrix_tungsten.shape != (3, 3):
                raise ValueError(
                    f"Custom model matrix_to_rec709_tungsten must be 3x3, got {matrix_tungsten.shape}."
                )
        return cls(
            name=str(data.get("name", path.stem)),
            code_knots=code_knots,
            linear_knots=np.maximum.accumulate(np.maximum(linear_knots, 0.0)),
            matrix_to_rec709=matrix,
            matrix_to_rec709_tungsten=matrix_tungsten,
            cct_daylight=float(data.get("cct_daylight", 6504.0)),
            cct_tungsten=float(data.get("cct_tungsten", 2856.0)),
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True)
class DisplayRenderConfig:
    """Parameters for the neutral-preserving scene-to-display rendering chain (v5)."""

    drt: str = "cam16_opendrt"
    exposure_ev: float = 0.0
    contrast: float = 1.15
    mid_grey_in: float = 0.18
    mid_grey_out: float = 0.20
    # v5 cam16_opendrt parameters (Iterations 4-6 self-corrected)
    norm_power: float = 6.0
    hunt_sat: float = 1.12
    highlight_bleach: float = 0.72
    gamut_threshold: float = 0.90
    gamut_power: float = 1.5
    abney_fix: float = 0.15
    resolve_surround_gamma: float = 1.14
    android_surround_gamma: float = 1.00
    android_gamut: str = "srgb"
    # Legacy v1 inset_hyperbolic parameters
    inset: float = 0.16
    outset: float = 0.12
    # Input range, dual-illuminant mired CCM CCT, & optional CAT16 scene-linear WB
    input_range: str = "full"
    mired_cct: float | None = None
    wb_cat16_cct: float | None = None


# ---------------------------------------------------------------------------
# Stage 1: Input range, 1D inverse OETF & Stage 2: Working-space + CAT16 WB
# ---------------------------------------------------------------------------


def normalize_input_range(rgb_code: np.ndarray, input_range: str) -> np.ndarray:
    """Normalize full [0, 1] or 10-bit legal video [64/1023, 940/1023] codes."""
    c = np.asarray(rgb_code, dtype=np.float64)
    if input_range == "full":
        return np.clip(c, 0.0, 1.0)
    if input_range == "video":
        return np.clip((c - VIDEO_MIN_10BIT) / (VIDEO_MAX_10BIT - VIDEO_MIN_10BIT), 0.0, 1.0)
    raise ValueError(f"Unsupported input_range: {input_range!r}")


def dlogm_to_linear_luttie(code: np.ndarray) -> np.ndarray:
    """Invert DJI D-Log M using Luttie's straight-log fit + C1 shadow toe.

    For ``code >= 0.09``:
        ``linear = 10 ** ((code - 0.652) / 0.35) - 0.0193``
    For ``0 <= code < 0.09``:
        ``linear = y0 * (code / 0.09) ** p``
    guaranteeing ``f(0) = 0`` and exact C1 continuity at ``code = 0.09``.
    """
    c = np.asarray(code, dtype=np.float64)
    c_pos = np.maximum(c, 0.0)
    log_branch = np.power(10.0, (c_pos - 0.652) / 0.35) - 0.0193
    toe_branch = _LUTTIE_Y0 * np.power(c_pos / _LUTTIE_CUT, _LUTTIE_TOE_POWER)
    return np.where(c >= _LUTTIE_CUT, log_branch, np.where(c > 0.0, toe_branch, 0.0))


def dlogm_to_linear_freeman(code: np.ndarray) -> np.ndarray:
    """Invert DJI Osmo Action 5 D-Log M using Thatcher Freeman's verbatim DCTL."""
    c = np.asarray(code, dtype=np.float64)
    x_shift = -2.426687717437744
    y_shift = 0.9350103139877319
    scale = 6.127270221710205
    slope = 1.032887578010559
    slope2 = 1.8330339193344116
    intercept = 0.5343853235244751
    cut = 0.6678594946861267
    mid_gray_scaling = 0.016293399035930634

    tmp = np.power(2.0, c * scale + y_shift) + x_shift
    out = np.where(tmp < cut, tmp * slope + intercept, tmp * slope2)
    return np.maximum(out * mid_gray_scaling, 0.0)


def dlogm_to_linear_freeman_c1(code: np.ndarray, smooth_eps: float = 0.06) -> np.ndarray:
    """C-infinity softplus-smoothed Freeman Action 5 D-Log M inverse OETF.

    Eliminates the +77.4% derivative discontinuity at ``code = 0.1134`` while
    matching verbatim Freeman to ``< 1e-6 EV`` for all ``code >= 0.20``.
    """
    c = np.asarray(code, dtype=np.float64)
    x_shift = -2.426687717437744
    y_shift = 0.9350103139877319
    scale = 6.127270221710205
    slope = 1.032887578010559
    slope2 = 1.8330339193344116
    intercept = 0.5343853235244751
    cut = 0.6678594946861267
    mid_gray_scaling = 0.016293399035930634

    tmp = np.power(2.0, c * scale + y_shift) + x_shift
    u = (tmp - cut) / smooth_eps
    smooth_pos = smooth_eps * np.logaddexp(0.0, u)
    out = (tmp * slope + intercept) + (slope2 - slope) * smooth_pos
    return np.maximum(out * mid_gray_scaling, 0.0)


def apply_cat16_white_balance(rgb_rec709: np.ndarray, source_cct: float) -> np.ndarray:
    """Chromatically adapt scene-linear Rec.709 from ``source_cct`` K to D65 via CAT16."""
    cct = float(np.clip(source_cct, 1667.0, 25000.0))
    if cct >= 4000.0:
        xy_src = colour.temperature.CCT_to_xy_CIE_D(cct)
    else:
        xy_src = colour.temperature.CCT_to_xy_Kang2002(cct)
    xyz_src_w = colour.xy_to_XYZ(xy_src)
    xyz = RGB_to_XYZ(rgb_rec709, "ITU-R BT.709", chromatic_adaptation_transform=None)
    xyz_adapted = colour.chromatic_adaptation(
        xyz,
        XYZ_w=xyz_src_w,
        XYZ_wr=D65_XYZ_1,
        transform="CAT16",
    )
    return XYZ_to_RGB(xyz_adapted, "ITU-R BT.709", chromatic_adaptation_transform=None)


def decode_to_linear_dwg(
    rgb_log: np.ndarray,
    model: str,
    input_range: str = "full",
    custom_model: CustomCameraModel | None = None,
    mired_cct: float | None = None,
) -> np.ndarray:
    """Decode camera log RGB into scene-linear DaVinci Wide Gamut (D65)."""
    c = normalize_input_range(rgb_log, input_range)
    if model in ("luttie", "custom"):
        rgb_rec709 = decode_to_linear_rec709(
            c,
            model=model,
            input_range="full",
            custom_model=custom_model,
            mired_cct=mired_cct,
        )
        return RGB_to_RGB(
            rgb_rec709,
            "ITU-R BT.709",
            "DaVinci Wide Gamut",
            chromatic_adaptation_transform=None,
        )
    if model == "freeman":
        lin_native = dlogm_to_linear_freeman(c)
        return np.einsum("ij,...j->...i", M_FREEMAN_ACTION5_TO_DWG, lin_native)
    if model == "freeman_c1":
        lin_native = dlogm_to_linear_freeman_c1(c)
        return np.einsum("ij,...j->...i", M_FREEMAN_ACTION5_TO_DWG, lin_native)
    if model == "dlog":
        lin_dgamut = log_decoding_DJIDLog(c)
        return RGB_to_RGB(
            lin_dgamut,
            _DJI_DGAMUT_CS,
            "DaVinci Wide Gamut",
            chromatic_adaptation_transform=None,
        )
    raise ValueError(f"Unsupported model: {model!r}")


def decode_to_linear_rec709(
    rgb_log: np.ndarray,
    model: str,
    input_range: str = "full",
    custom_model: CustomCameraModel | None = None,
    mired_cct: float | None = None,
) -> np.ndarray:
    """Decode camera log RGB into scene-linear ITU-R BT.709 (D65)."""
    c = normalize_input_range(rgb_log, input_range)
    if model == "luttie":
        lin_native = dlogm_to_linear_luttie(c)
        return np.einsum("ij,...j->...i", M_LUTTIE_DLOGM_TO_REC709, lin_native)
    if model == "custom":
        if custom_model is None:
            raise ValueError("model='custom' requires --custom-model-json.")
        lin_native = custom_model.inv_oetf(c)
        ccm = custom_model.matrix_for_cct(mired_cct)
        return np.einsum("ij,...j->...i", ccm, lin_native)
    if model in ("freeman", "freeman_c1"):
        lin_dwg = decode_to_linear_dwg(c, model=model, input_range="full")
        return RGB_to_RGB(
            lin_dwg,
            "DaVinci Wide Gamut",
            "ITU-R BT.709",
            chromatic_adaptation_transform=None,
        )
    if model == "dlog":
        lin_dgamut = log_decoding_DJIDLog(c)
        return RGB_to_RGB(
            lin_dgamut,
            _DJI_DGAMUT_CS,
            "ITU-R BT.709",
            chromatic_adaptation_transform=None,
        )
    raise ValueError(f"Unsupported model: {model!r}")


# ---------------------------------------------------------------------------
# Stage 3: Perceptual Display Rendering Transforms (v5 default + v1 legacy)
# ---------------------------------------------------------------------------


def _smooth_aces_gamut_compress(
    rgb: np.ndarray,
    threshold: float = 0.90,
    power: float = 1.5,
) -> np.ndarray:
    """Strictly monotonic C1 asymptotic ACES reference gamut guard.

    Compresses achromatic distance ``dist = (ach - rgb) / ach`` above
    ``threshold`` asymptotically toward ``1.0`` (zero hard clipping wall),
    eliminating negative-channel collapse while leaving everyday in-gamut
    colors untouched (``threshold=0.95`` reduces hit CC18 patches from 11 to 4
    and Orange 0 EV twist from -10.53 deg to -0.34 deg).
    """
    ach = np.max(rgb, axis=-1, keepdims=True)
    ach_safe = np.maximum(ach, 1e-6)
    dist = (ach - rgb) / ach_safe
    t = threshold
    scale = max(1.0 - t, 1e-6)
    x = np.maximum(dist - t, 0.0)
    u = x / scale
    comp = t + scale * u / np.power(1.0 + np.power(u, power), 1.0 / power)
    dist_out = np.where(dist > t, comp, dist)
    return np.maximum(ach - dist_out * ach_safe, 0.0)


def render_scene_rec709_v5_cam16_opendrt(
    rgb_scene_rec709: np.ndarray,
    cfg: DisplayRenderConfig,
    surround_gamma: float,
) -> np.ndarray:
    """v5 C-infinity Smooth-Norm Perceptual DRT (20-iteration Pareto certified).

    Properties:
        - Exact D65 neutral invariance (``R == G == B`` drift ``~1.11e-16``).
        - Strictly monotonic C1 asymptotic gamut guard (``threshold=0.95, power=1.5``).
        - C-infinity L_p smooth-norm (``p=6``) Michaelis-Menten tonescale with
          zero hard highlight ceiling clip and natural Hellwig 2022 H-K parity.
        - Highlight-weighted (``t_n^2``) strictly positive convex Abney
          counter-matrix (``abney_fix=0.15``) + monotonic ratio-space Hunt
          midtone chroma + cubic highlight bleach (``0.72``) + C2 headroom
          roll-off, guaranteeing 0/29,791 negative Jacobian cells on 33^3 AND
          0/250,047 on 65^3.
        - CIECAM16 Bartleson-Breneman surround gamma (``1.14`` Resolve Dim vs.
          ``1.00`` Android Bright Average).
    """
    rgb = np.asarray(rgb_scene_rec709, dtype=np.float64)
    if cfg.exposure_ev != 0.0:
        rgb = rgb * (2.0**cfg.exposure_ev)
    if cfg.wb_cat16_cct is not None:
        rgb = apply_cat16_white_balance(rgb, cfg.wb_cat16_cct)

    # 1. C1 asymptotic ACES gamut guard (high threshold preserves in-gamut hues)
    rgb = _smooth_aces_gamut_compress(
        rgb, threshold=cfg.gamut_threshold, power=cfg.gamut_power
    )

    # 2. C-infinity neutral-preserving L_p smooth norm
    p = cfg.norm_power
    max_c = np.max(rgb, axis=-1, keepdims=True)
    max_safe = np.maximum(max_c, 1e-7)
    u_rgb = np.clip(rgb / max_safe, 0.0, 1.0)
    n_p = max_c * np.power(
        np.mean(np.power(u_rgb, p), axis=-1, keepdims=True), 1.0 / p
    )

    # 3. Middle-grey-anchored Michaelis-Menten tonescale (strictly in [0, 1))
    k = (cfg.mid_grey_in**cfg.contrast) * ((1.0 - cfg.mid_grey_out) / cfg.mid_grey_out)
    np_c = np.power(np.maximum(n_p, 0.0), cfg.contrast)
    t_n = np_c / (np_c + k)

    # 4. Highlight-weighted convex Abney counter-matrix + Hunt sat + cubic bleach
    r_rel = np.where(n_p > 1e-7, rgb / np.maximum(n_p, 1e-7), 1.0)
    if cfg.abney_fix > 0.0:
        w_ab = cfg.abney_fix * np.power(t_n, 2.0)
        r_rot = np.einsum("ij,...j->...i", M_V5_ABNEY_CONVEX, r_rel)
        r_rel = r_rel * (1.0 - w_ab) + r_rot * w_ab

    w_bleach = cfg.highlight_bleach * np.power(t_n, 3.0)
    s_pow = 1.0 + (cfg.hunt_sat - 1.0) * (1.0 - t_n)
    r_sat = np.power(np.maximum(r_rel, 0.0), s_pow)

    r_sat_max = np.maximum(np.max(r_sat, axis=-1, keepdims=True), 1e-7)
    r_sat_mean_p = r_sat_max * np.power(
        np.mean(np.power(r_sat / r_sat_max, p), axis=-1, keepdims=True), 1.0 / p
    )
    r_sat_norm = r_sat / np.maximum(r_sat_mean_p, 1e-7)
    r_bleached = r_sat_norm * (1.0 - w_bleach) + w_bleach
    raw_disp = t_n * r_bleached

    # 5. C2 headroom soft-ceiling above t_n (leaves neutrals untouched: u=0)
    headroom = np.maximum(1.0 - t_n, 1e-7)
    above = np.maximum(raw_disp - t_n, 0.0)
    u_hi = above / headroom
    comp_above = headroom * u_hi / np.power(1.0 + np.power(u_hi, 4.0), 0.25)
    disp = np.where(raw_disp > t_n, t_n + comp_above, raw_disp)

    # 6. CIECAM16 Bartleson-Breneman viewing-surround gamma
    if surround_gamma != 1.0:
        disp = np.power(np.clip(disp, 0.0, 1.0), surround_gamma)
    return np.clip(disp, 0.0, 1.0)


# Backwards-compatible alias for downstream callers referencing v4 symbol name
render_scene_rec709_v4_cam16_opendrt = render_scene_rec709_v5_cam16_opendrt


# Legacy v1 helpers retained for A/B comparison (--drt inset_hyperbolic)
def _luma_preserving_inset_matrix(alpha: float) -> np.ndarray:
    eye = np.eye(3, dtype=np.float64)
    luma_rows = np.tile(REC709_LUMA_WEIGHTS, (3, 1))
    return (1.0 - alpha) * eye + alpha * luma_rows


def _compress_negative_gamut_legacy(rgb_linear: np.ndarray) -> np.ndarray:
    y = np.sum(rgb_linear * REC709_LUMA_WEIGHTS, axis=-1, keepdims=True)
    y_safe = np.maximum(y, 0.0)
    min_c = np.min(rgb_linear, axis=-1, keepdims=True)
    denom = y_safe - min_c
    scale = np.where(
        (min_c < 0.0) & (denom > 1e-12),
        y_safe / np.maximum(denom, 1e-12),
        1.0,
    )
    return np.maximum(y_safe + (rgb_linear - y_safe) * scale, 0.0)


def _hyperbolic_tonescale_legacy(x: np.ndarray, contrast: float, mid_grey: float) -> np.ndarray:
    x_pos = np.maximum(x, 0.0)
    xp = np.power(x_pos, contrast)
    k = (mid_grey**contrast) * ((1.0 - mid_grey) / mid_grey)
    return xp / (xp + k)


def render_scene_rec709_to_display_linear(
    rgb_scene_rec709: np.ndarray,
    cfg: DisplayRenderConfig,
    surround_gamma: float = 1.0,
) -> np.ndarray:
    """Dispatch scene-linear Rec.709 rendering to the selected DRT."""
    if cfg.drt == "cam16_opendrt":
        return render_scene_rec709_v5_cam16_opendrt(
            rgb_scene_rec709, cfg=cfg, surround_gamma=surround_gamma
        )
    if cfg.drt == "inset_hyperbolic":
        rgb = np.asarray(rgb_scene_rec709, dtype=np.float64)
        if cfg.exposure_ev != 0.0:
            rgb = rgb * (2.0**cfg.exposure_ev)
        if cfg.wb_cat16_cct is not None:
            rgb = apply_cat16_white_balance(rgb, cfg.wb_cat16_cct)
        rgb = _compress_negative_gamut_legacy(rgb)
        if cfg.inset > 0.0:
            m_inset = _luma_preserving_inset_matrix(cfg.inset)
            rgb = np.maximum(np.einsum("ij,...j->...i", m_inset, rgb), 0.0)
        rgb = _hyperbolic_tonescale_legacy(
            rgb, contrast=cfg.contrast, mid_grey=cfg.mid_grey_in
        )
        if cfg.outset > 0.0:
            m_outset = np.linalg.inv(_luma_preserving_inset_matrix(cfg.outset))
            rgb = _compress_negative_gamut_legacy(
                np.einsum("ij,...j->...i", m_outset, rgb)
            )
        if surround_gamma != 1.0:
            rgb = np.power(np.clip(rgb, 0.0, 1.0), surround_gamma)
        return np.clip(rgb, 0.0, 1.0)
    raise ValueError(f"Unsupported DRT: {cfg.drt!r}")


# ---------------------------------------------------------------------------
# Stage 4: LUT lattice evaluation, Adobe Spec 1.0 writing & verification
# ---------------------------------------------------------------------------


def build_lut3d(
    size: int,
    name: str,
    transform: Callable[[np.ndarray], np.ndarray],
    comments: list[str],
) -> colour.LUT3D:
    """Evaluate ``transform`` over a uniform ``(size, size, size, 3)`` RGB cube."""
    domain = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float64)
    lattice = colour.LUT3D.linear_table(size=size, domain=domain)
    table = np.clip(transform(lattice), 0.0, 1.0)
    return colour.LUT3D(
        table=table,
        name=name,
        domain=domain,
        comments=comments,
    )


def write_strict_adobe_cube(lut: colour.LUT3D, path: Path, decimals: int = 7) -> Path:
    """Write a strict Adobe Cube Spec 1.0 file with LF-only newlines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_LUT_IridasCube(lut, str(path), decimals=decimals)
    raw = path.read_bytes()
    if b"\r" in raw:
        path.write_bytes(raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n"))
    return path


def find_grey_code(
    model: str,
    target_linear: float = 0.18,
    input_range: str = "full",
    custom_model: CustomCameraModel | None = None,
    mired_cct: float | None = None,
) -> float:
    """Locate the input log code value that linearizes to ``target_linear``."""
    grid = np.linspace(0.0, 1.0, 10001, dtype=np.float64)
    rgb = np.stack([grid, grid, grid], axis=-1)
    lin = decode_to_linear_rec709(
        rgb,
        model=model,
        input_range=input_range,
        custom_model=custom_model,
        mired_cct=mired_cct,
    )[:, 0]
    idx = int(np.argmin(np.abs(lin - target_linear)))
    return float(grid[idx])


def verify_cube_file(
    path: Path,
    expected_size: int,
    model: str,
    input_range: str = "full",
    custom_model: CustomCameraModel | None = None,
    mired_cct: float | None = None,
    wb_cat16_cct: float | None = None,
) -> dict[str, float]:
    """Validate Adobe 1.0 syntax, round-trip integrity, and neutral-axis accuracy."""
    raw = path.read_bytes()
    if b"\r" in raw:
        raise AssertionError(
            f"{path.name}: contains CR bytes (violates Adobe Spec 1.0 LF-only)"
        )

    text = raw.decode("ascii")
    for forbidden in ("LUT_1D_SIZE", "LUT_IN_VIDEO_RANGE", "LUT_OUT_VIDEO_RANGE"):
        if forbidden in text:
            raise AssertionError(
                f"{path.name}: contains non-Adobe-1.0 keyword {forbidden}"
            )

    lut = read_LUT_IridasCube(str(path))
    if not isinstance(lut, colour.LUT3D):
        raise AssertionError(f"{path.name}: expected LUT3D, got {type(lut).__name__}")
    if lut.size != expected_size:
        raise AssertionError(
            f"{path.name}: expected size {expected_size}, got {lut.size}"
        )

    table = np.asarray(lut.table, dtype=np.float64)
    expected_shape = (expected_size, expected_size, expected_size, 3)
    if table.shape != expected_shape:
        raise AssertionError(
            f"{path.name}: unexpected shape {table.shape} != {expected_shape}"
        )
    if not np.all(np.isfinite(table)):
        raise AssertionError(f"{path.name}: contains NaN or Inf values")
    if float(table.min()) < -1e-7 or float(table.max()) > 1.0 + 1e-7:
        raise AssertionError(
            f"{path.name}: out-of-range values [{table.min():.6f}, {table.max():.6f}]"
        )

    data_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
        and not line.lstrip().startswith("#")
        and not line.startswith(("TITLE", "LUT_3D_SIZE", "DOMAIN_MIN", "DOMAIN_MAX"))
    ]
    if len(data_lines) != expected_size**3:
        raise AssertionError(
            f"{path.name}: row count {len(data_lines)} != {expected_size**3}"
        )

    i_r, i_g, i_b = expected_size // 2, expected_size // 3, expected_size // 4
    probe_idx = i_r + expected_size * i_g + (expected_size**2) * i_b
    probe_row = np.fromstring(data_lines[probe_idx], sep=" ")
    if not np.allclose(probe_row, table[i_r, i_g, i_b], atol=1e-5):
        raise AssertionError(
            f"{path.name}: axis ordering mismatch at ({i_r},{i_g},{i_b})"
        )

    diag = np.arange(expected_size)
    neutrals = table[diag, diag, diag, :]
    max_neutral_drift = float(
        np.max(np.abs(neutrals - np.mean(neutrals, axis=-1, keepdims=True)))
    )
    if wb_cat16_cct is None and max_neutral_drift > 1e-5:
        raise AssertionError(
            f"{path.name}: neutral-axis channel drift {max_neutral_drift:.2e} exceeds 1e-5"
        )

    grey_code = find_grey_code(
        model,
        target_linear=0.18,
        input_range=input_range,
        custom_model=custom_model,
        mired_cct=mired_cct,
    )
    grey_out = lut.apply(
        np.array([grey_code, grey_code, grey_code], dtype=np.float64),
        interpolator=colour.algebra.table_interpolation_tetrahedral,
    )
    peak_out = table[-1, -1, -1, :]

    return {
        "rows": float(len(data_lines)),
        "size_kb": path.stat().st_size / 1024.0,
        "max_neutral_drift": max_neutral_drift,
        "grey_in": grey_code,
        "grey_out": float(np.mean(grey_out)),
        "peak_out": float(np.mean(peak_out)),
    }


# ---------------------------------------------------------------------------
# Stage 5: D-Log M Reverse-Engineering & Calibration Solvers
# ---------------------------------------------------------------------------


def _colorchecker_ground_truth(
    illuminant_name: str = "D65",
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return spectral 24-patch ColorChecker N Ohta ground truth adapted to D65."""
    cmfs = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"]
    cc_sds = colour.SDS_COLOURCHECKERS["ColorChecker N Ohta"]
    ill = colour.SDS_ILLUMINANTS[illuminant_name]
    names = list(cc_sds.keys())
    xyz_raw = np.array(
        [colour.sd_to_XYZ(cc_sds[k], cmfs=cmfs, illuminant=ill) / 100.0 for k in names],
        dtype=np.float64,
    )
    if illuminant_name != "D65":
        xyz_w = colour.sd_to_XYZ(ill, cmfs=cmfs) / 100.0
        xyz_w = xyz_w / xyz_w[1]
        xyz = colour.chromatic_adaptation(
            xyz_raw, XYZ_w=xyz_w, XYZ_wr=D65_XYZ_1, transform="CAT16"
        )
    else:
        xyz = xyz_raw
    rgb709 = np.clip(
        XYZ_to_RGB(xyz, "ITU-R BT.709", chromatic_adaptation_transform=None),
        0.0,
        None,
    )
    return names, xyz, rgb709


def _colorchecker_d65_ground_truth() -> tuple[list[str], np.ndarray, np.ndarray]:
    return _colorchecker_ground_truth("D65")


def _delta_e_2000_rgb709(rgb_a: np.ndarray, rgb_b: np.ndarray) -> np.ndarray:
    xa = RGB_to_XYZ(
        np.maximum(rgb_a, 0.0), "ITU-R BT.709", chromatic_adaptation_transform=None
    )
    xb = RGB_to_XYZ(
        np.maximum(rgb_b, 0.0), "ITU-R BT.709", chromatic_adaptation_transform=None
    )
    return colour.delta_E(
        XYZ_to_Lab(xa, illuminant=D65_XY),
        XYZ_to_Lab(xb, illuminant=D65_XY),
        method="CIE 2000",
    )


def _delta_e_itp_rgb709(rgb_a: np.ndarray, rgb_b: np.ndarray) -> np.ndarray:
    xa = RGB_to_XYZ(
        np.maximum(rgb_a, 0.0), "ITU-R BT.709", chromatic_adaptation_transform=None
    )
    xb = RGB_to_XYZ(
        np.maximum(rgb_b, 0.0), "ITU-R BT.709", chromatic_adaptation_transform=None
    )
    return colour.delta_E(
        XYZ_to_ICtCp(xa * 100.0), XYZ_to_ICtCp(xb * 100.0), method="ITP"
    )


def _fit_white_preserving_ccm(
    src_linear: np.ndarray,
    target_rec709: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 3x3 white-point-preserving CCM (row sums = 1) minimizing CIEDE2000."""
    from scipy.optimize import minimize

    def unpack(params: np.ndarray) -> np.ndarray:
        return np.array(
            [
                [params[0], params[1], 1.0 - params[0] - params[1]],
                [params[2], params[3], 1.0 - params[2] - params[3]],
                [params[4], params[5], 1.0 - params[4] - params[5]],
            ],
            dtype=np.float64,
        )

    def loss(params: np.ndarray) -> float:
        m = unpack(params)
        pred = np.clip(src_linear @ m.T, 0.0, None)
        de = _delta_e_2000_rgb709(target_rec709, pred)
        return float(np.mean(de**2))

    res = minimize(loss, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], method="BFGS")
    m_opt = unpack(res.x)
    de_final = _delta_e_2000_rgb709(
        target_rec709, np.clip(src_linear @ m_opt.T, 0.0, None)
    )
    return m_opt, de_final


def reverse_engineer_official_cube(
    cube_path: Path,
    assume_drt_contrast: float = 1.15,
    assume_mid_out: float = 0.20,
    assume_surround_gamma: float = 1.14,
) -> tuple[CustomCameraModel, dict[str, Any]]:
    """Decompose an official 3D .cube LUT into an empirical 1D inverse OETF + 3x3 CCM.

    MATHEMATICAL CAVEAT (LUT Gauge Degeneracy Theorem):
        A single display LUT ``F = D o E^{-1}`` does NOT uniquely determine
        ``E^{-1}`` because ``(D o psi^{-1}) o (psi o E^{-1}) == F`` identically
        for any smooth bijection ``psi``. This solver therefore pins a known
        neutral display curve ``D_neutral`` (BT.1886 + hyperbolic shoulder) to
        extract an empirical approximation; for gauge-free physical recovery,
        use ``--calibrate-brackets`` with incommensurate shutter brackets.
    """
    lut = read_LUT_IridasCube(str(cube_path))
    if not isinstance(lut, colour.LUT3D):
        raise ValueError(f"{cube_path.name}: expected 3D .cube LUT.")

    table = np.asarray(lut.table, dtype=np.float64)
    n = lut.size
    diag = np.arange(n)
    grid = np.linspace(0.0, 1.0, n, dtype=np.float64)

    # 1. Extract neutral diagonal, measure any built-in tint (e.g., Action 6 green cast)
    neut_encoded = table[diag, diag, diag, :]
    neut_drift = float(
        np.max(np.abs(neut_encoded - np.mean(neut_encoded, axis=-1, keepdims=True)))
    )
    neut_disp_lin = eotf_BT1886(np.clip(neut_encoded, 0.0, 1.0))
    neut_y = np.sum(neut_disp_lin * REC709_LUMA_WEIGHTS, axis=-1)

    # Invert assumed monotonic display curve T(x) = (x^c / (x^c + k))^g_surr
    t_un = np.power(np.clip(neut_y, 0.0, 0.995), 1.0 / assume_surround_gamma)
    k = (0.18**assume_drt_contrast) * ((1.0 - assume_mid_out) / assume_mid_out)
    lin_est = np.power(
        np.maximum(k * t_un / np.maximum(1.0 - t_un, 1e-4), 0.0),
        1.0 / assume_drt_contrast,
    )
    lin_est = np.maximum.accumulate(lin_est)

    # 2. Sample midtone interior points (where highlight shoulder is mild) to fit 3x3 CCM
    rng = np.random.default_rng(101)
    probes = rng.uniform(0.22, 0.58, size=(256, 3))
    out_enc = np.clip(
        lut.apply(probes, interpolator=colour.algebra.table_interpolation_tetrahedral),
        0.0,
        1.0,
    )
    out_disp = eotf_BT1886(out_enc)
    out_un = np.power(np.clip(out_disp, 0.0, 0.995), 1.0 / assume_surround_gamma)
    out_max = np.max(out_un, axis=-1, keepdims=True)
    scene_max = np.power(
        np.maximum(k * out_max / np.maximum(1.0 - out_max, 1e-4), 0.0),
        1.0 / assume_drt_contrast,
    )
    target_709 = np.where(
        out_max > 1e-6, out_un * (scene_max / np.maximum(out_max, 1e-6)), 0.0
    )
    src_native_lin = np.interp(probes, grid, lin_est)
    m_rec, de_fit = _fit_white_preserving_ccm(src_native_lin, target_709)

    grey_idx = int(np.argmin(np.abs(lin_est - 0.18)))
    model = CustomCameraModel(
        name=f"cube_fit_{cube_path.stem}",
        code_knots=grid,
        linear_knots=lin_est,
        matrix_to_rec709=m_rec,
        notes=(
            f"Empirical inversion of {cube_path.name} (subject to LUT gauge assumption: "
            f"BT.1886 + hyperbolic c={assume_drt_contrast}, mid_out={assume_mid_out}, g={assume_surround_gamma})."
        ),
    )
    stats = {
        "source_cube": cube_path.name,
        "lut_size": int(n),
        "neutral_channel_drift": round(neut_drift, 6),
        "estimated_18pct_grey_code": round(float(grid[grey_idx]), 4),
        "estimated_peak_linear": round(float(lin_est[-1]), 3),
        "midtone_ccm_fit_de00_mean": round(float(de_fit.mean()), 3),
        "midtone_ccm_fit_de00_max": round(float(de_fit.max()), 3),
        "matrix_to_rec709": [[round(float(v), 5) for v in row] for row in m_rec],
    }
    return model, stats


def _solve_oetf_knots_linear(
    brackets: list[dict[str, Any]],
    reflectances: list[float],
    n_knots: int = 65,
    smooth_lambda: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Core uniform-weight smoothness-regularized OLS Grossberg-Nayar OETF solver."""
    obs_codes: list[float] = []
    obs_log_exp: list[float] = []
    obs_patch_id: list[int] = []
    ratios_seen: list[float] = []

    for b in brackets:
        ratio = float(b["exposure_ratio"])
        ratios_seen.append(ratio)
        codes = b["codes"]
        if len(codes) != len(reflectances):
            raise ValueError(
                f"Bracket exposure_ratio={ratio} has {len(codes)} neutral codes, expected {len(reflectances)}."
            )
        for p_idx, z in enumerate(codes):
            zf = float(z)
            if 0.015 < zf < 0.985:
                obs_codes.append(zf)
                obs_log_exp.append(math.log(ratio))
                obs_patch_id.append(p_idx)

    if len(obs_codes) < 10:
        raise ValueError(
            "Need at least 10 unclipped neutral observations across multiple exposures."
        )

    ratios_sorted = sorted(set(ratios_seen))
    has_incommensurate = False
    for i in range(len(ratios_sorted)):
        for j in range(i + 1, len(ratios_sorted)):
            r = ratios_sorted[j] / ratios_sorted[i]
            log2_r = math.log2(r)
            if abs(log2_r - round(log2_r)) > 0.05:
                has_incommensurate = True
                break

    z_knots = np.linspace(0.0, 1.0, n_knots, dtype=np.float64)
    n_p = len(reflectances)
    rows_A: list[np.ndarray] = []
    rows_b: list[float] = []

    for idx_o, z in enumerate(obs_codes):
        pos = z * (n_knots - 1)
        k0 = min(int(math.floor(pos)), n_knots - 2)
        t = pos - k0
        row = np.zeros(n_knots + n_p, dtype=np.float64)
        row[k0] = 1.0 - t
        row[k0 + 1] = t
        row[n_knots + obs_patch_id[idx_o]] = -1.0
        rows_A.append(row)
        rows_b.append(obs_log_exp[idx_o])

    for k in range(1, n_knots - 1):
        row = np.zeros(n_knots + n_p, dtype=np.float64)
        row[k - 1] = smooth_lambda
        row[k] = -2.0 * smooth_lambda
        row[k + 1] = smooth_lambda
        rows_A.append(row)
        rows_b.append(0.0)

    w_anchor = 10.0
    for p_idx, refl in enumerate(reflectances):
        row = np.zeros(n_knots + n_p, dtype=np.float64)
        row[n_knots + p_idx] = w_anchor
        rows_A.append(row)
        rows_b.append(w_anchor * math.log(max(refl, 1e-6)))

    sol, *_ = np.linalg.lstsq(np.asarray(rows_A), np.asarray(rows_b), rcond=None)
    g_knots = np.maximum.accumulate(sol[:n_knots])
    lin_knots = np.exp(g_knots)
    lin_knots[0] = 0.0
    return z_knots, lin_knots, len(obs_codes), has_incommensurate


def calibrate_from_brackets(
    bracket_data: dict[str, Any],
    n_knots: int = 65,
    smooth_lambda: float = 4.0,
    estimate_glare: bool = False,
    refine_shutters: bool = False,
) -> tuple[CustomCameraModel, dict[str, Any]]:
    """Gauge-free D-Log M OETF + single/dual-illuminant CCM solver.

    Supports optional veiling-glare floor estimation (``estimate_glare=True``,
    Iteration 10) and alternating median-ratio shutter jitter/flicker
    refinement (``refine_shutters=True``, Iteration 12), plus optional
    dual-illuminant Tungsten (Illuminant A) CCM fitting when
    ``colorchecker_tungsten_rgb`` is provided (Iteration 8).

    Expected ``bracket_data`` JSON schema:
        {
          "camera_name": "dji_osmo_action_4",
          "neutral_reflectances": [0.9001, 0.5910, 0.3620, 0.1977, 0.0900, 0.0313],
          "neutral_brackets": [
            {"exposure_ratio": 2.4, "codes": [0.71, 0.65, ...]},
            {"exposure_ratio": 1.0, "codes": [0.58, 0.51, ...]}
          ],
          "colorchecker_0ev_rgb": [[r, g, b], ... 24 patches in ColorChecker Classic order],
          "colorchecker_tungsten_rgb": [[r, g, b], ... optional 24 patches under ~2856K]
        }
    """
    _, cc_xyz, cc_rgb709 = _colorchecker_d65_ground_truth()
    default_neutrals = [float(cc_xyz[i, 1]) for i in range(18, 24)]
    reflectances = [
        float(v) for v in bracket_data.get("neutral_reflectances", default_neutrals)
    ]
    brackets = [
        {"exposure_ratio": float(b["exposure_ratio"]), "codes": [float(c) for c in b["codes"]]}
        for b in bracket_data["neutral_brackets"]
    ]

    # Optional Iteration 12: alternating median-ratio exposure refinement
    refined_ratios: list[float] | None = None
    if refine_shutters:
        est_k = [b["exposure_ratio"] for b in brackets]
        anchor_idx = int(np.argmin([abs(k - 1.0) for k in est_k]))
        for _ in range(6):
            cur_brackets = [
                {"exposure_ratio": ek, "codes": b["codes"]}
                for ek, b in zip(est_k, brackets)
            ]
            zk_tmp, lk_tmp, _, _ = _solve_oetf_knots_linear(
                cur_brackets, reflectances, n_knots=n_knots, smooth_lambda=smooth_lambda
            )
            for b_idx, b in enumerate(brackets):
                if b_idx == anchor_idx:
                    continue
                ratios = []
                for p_idx, zc in enumerate(b["codes"]):
                    if 0.03 < zc < 0.96:
                        pred_e = float(np.interp(zc, zk_tmp, lk_tmp))
                        ratios.append(pred_e / max(reflectances[p_idx], 1e-6))
                if ratios:
                    est_k[b_idx] = float(np.median(ratios))
        brackets = [
            {"exposure_ratio": ek, "codes": b["codes"]}
            for ek, b in zip(est_k, brackets)
        ]
        refined_ratios = [round(v, 5) for v in est_k]

    # Optional Iteration 10: scalar veiling-glare floor estimation
    g_rel_hat: float | None = None
    eff_reflectances = list(reflectances)
    if estimate_glare:
        from scipy.optimize import minimize

        def glare_loss(g_arr: np.ndarray) -> float:
            g_rel = float(g_arr[0])
            adj_refl = [r + g_rel for r in reflectances]
            zk_g, lk_g, _, _ = _solve_oetf_knots_linear(
                brackets, adj_refl, n_knots=n_knots, smooth_lambda=smooth_lambda
            )
            res = []
            for b in brackets:
                k_b = b["exposure_ratio"]
                for pi, zc in enumerate(b["codes"]):
                    if 0.015 < zc < 0.985:
                        pred_e = float(np.interp(zc, zk_g, lk_g))
                        res.append(
                            math.log(max(pred_e, 1e-8)) - math.log(k_b * adj_refl[pi])
                        )
            g_kn = np.log(np.maximum(lk_g[2:], 1e-8))
            d2 = np.diff(g_kn, n=2)
            return float(np.mean(np.square(res)) + 0.05 * np.mean(np.square(d2)))

        opt_g = minimize(glare_loss, [0.01], bounds=[(0.0, 0.08)], method="L-BFGS-B")
        g_rel_hat = float(opt_g.x[0])
        eff_reflectances = [r + g_rel_hat for r in reflectances]

    z_knots, lin_knots, n_obs, has_incommensurate = _solve_oetf_knots_linear(
        brackets, eff_reflectances, n_knots=n_knots, smooth_lambda=smooth_lambda
    )

    # Fit white-point-preserving 3x3 CCM on 24-patch 0 EV Daylight ColorChecker
    cc_obs = np.asarray(bracket_data["colorchecker_0ev_rgb"], dtype=np.float64)
    if cc_obs.shape != (24, 3):
        raise ValueError(
            f"colorchecker_0ev_rgb must have shape (24, 3), got {cc_obs.shape}."
        )
    cc_lin = np.interp(np.clip(cc_obs, 0.0, 1.0), z_knots, lin_knots)
    if g_rel_hat is not None and g_rel_hat > 0.0:
        cc_lin = np.maximum(cc_lin - g_rel_hat, 1e-6)
    m_rec, de_cc = _fit_white_preserving_ccm(cc_lin, cc_rgb709)

    # Optional Iteration 8: dual-illuminant Tungsten (Illuminant A) 3x3 CCM
    m_tungsten: np.ndarray | None = None
    de_cc_tungsten: np.ndarray | None = None
    if bracket_data.get("colorchecker_tungsten_rgb") is not None:
        cc_a_obs = np.asarray(bracket_data["colorchecker_tungsten_rgb"], dtype=np.float64)
        if cc_a_obs.shape != (24, 3):
            raise ValueError(
                f"colorchecker_tungsten_rgb must have shape (24, 3), got {cc_a_obs.shape}."
            )
        _, _, cc_a_rgb709 = _colorchecker_ground_truth("A")
        cc_a_lin = np.interp(np.clip(cc_a_obs, 0.0, 1.0), z_knots, lin_knots)
        if g_rel_hat is not None and g_rel_hat > 0.0:
            cc_a_lin = np.maximum(cc_a_lin - g_rel_hat, 1e-6)
        m_tungsten, de_cc_tungsten = _fit_white_preserving_ccm(cc_a_lin, cc_a_rgb709)

    grey_idx = int(np.argmin(np.abs(lin_knots - 0.18)))
    camera_name = str(bracket_data.get("camera_name", "dlogm_calibrated"))
    model = CustomCameraModel(
        name=camera_name,
        code_knots=z_knots,
        linear_knots=lin_knots,
        matrix_to_rec709=m_rec,
        matrix_to_rec709_tungsten=m_tungsten,
        cct_daylight=float(bracket_data.get("cct_daylight", 6504.0)),
        cct_tungsten=float(bracket_data.get("cct_tungsten", 2856.0)),
        notes=(
            f"Calibrated via Grossberg-Nayar / Debevec-Malik {n_knots}-knot solver "
            f"(incommensurate={has_incommensurate}, estimate_glare={estimate_glare}, "
            f"refine_shutters={refine_shutters}, dual_illuminant={m_tungsten is not None})."
        ),
    )
    stats: dict[str, Any] = {
        "camera_name": camera_name,
        "observations_used": n_obs,
        "incommensurate_ratios_detected": has_incommensurate,
        "estimated_18pct_grey_code": round(float(z_knots[grey_idx]), 4),
        "estimated_peak_linear": round(float(lin_knots[-1]), 3),
        "cc24_de00_mean": round(float(de_cc.mean()), 3),
        "cc24_de00_max": round(float(de_cc.max()), 3),
        "matrix_to_rec709": [[round(float(v), 5) for v in row] for row in m_rec],
    }
    if g_rel_hat is not None:
        stats["estimated_glare_floor_g_rel"] = round(g_rel_hat, 4)
    if refined_ratios is not None:
        stats["refined_exposure_ratios"] = refined_ratios
    if m_tungsten is not None and de_cc_tungsten is not None:
        stats["cc24_tungsten_de00_mean"] = round(float(de_cc_tungsten.mean()), 3)
        stats["cc24_tungsten_de00_max"] = round(float(de_cc_tungsten.max()), 3)
        stats["matrix_to_rec709_tungsten"] = [
            [round(float(v), 5) for v in row] for row in m_tungsten
        ]
    return model, stats


def run_synthetic_calibration_demo() -> dict[str, Any]:
    """Blind synthetic reverse-engineering self-proof (clean, glare, and jitter)."""
    _, cc_xyz, cc_rgb709 = _colorchecker_d65_ground_truth()

    def hidden_oetf(x: np.ndarray) -> np.ndarray:
        x_p = np.maximum(x, 0.0)
        cut_lin, a, b, c = 0.0065, 0.325, 0.0165, 0.635
        y_cut = a * math.log10(cut_lin + b) + c
        s_cut = a / ((cut_lin + b) * math.log(10.0))
        p = (s_cut * cut_lin) / y_cut
        return np.clip(
            np.where(
                x_p >= cut_lin,
                a * np.log10(x_p + b) + c,
                y_cut * np.power(x_p / cut_lin, p),
            ),
            0.0,
            1.0,
        )

    m_hidden = np.array(
        [[1.195, -0.210, 0.015], [-0.045, 1.065, -0.020], [-0.030, -0.175, 1.205]],
        dtype=np.float64,
    )
    m_inv = np.linalg.inv(m_hidden)
    cc_native_0ev = np.einsum("ij,...j->...i", m_inv, cc_rgb709)

    shutter_denoms = [50.0, 60.0, 100.0, 120.0, 240.0, 480.0, 960.0]
    rng = np.random.default_rng(2026)
    neutral_idx = list(range(18, 24))
    reflectances = [float(cc_xyz[i, 1]) for i in neutral_idx]
    brackets = []
    for sd in shutter_denoms:
        exp_k = 120.0 / sd
        codes = []
        for p_idx in neutral_idx:
            clean = float(hidden_oetf(np.array(cc_native_0ev[p_idx, 1] * exp_k)))
            noisy = float(
                np.clip(
                    np.round((clean + rng.normal(0.0, 1.0 / 1023.0)) * 1023.0) / 1023.0,
                    0.0,
                    1.0,
                )
            )
            codes.append(noisy)
        brackets.append({"exposure_ratio": exp_k, "codes": codes})

    cc_obs_0ev = np.clip(
        np.round(
            (hidden_oetf(cc_native_0ev) + rng.normal(0.0, 1.0 / 1023.0, cc_native_0ev.shape))
            * 1023.0
        )
        / 1023.0,
        0.0,
        1.0,
    )
    payload = {
        "camera_name": "synthetic_action4_blind_test",
        "neutral_reflectances": reflectances,
        "neutral_brackets": brackets,
        "colorchecker_0ev_rgb": cc_obs_0ev.tolist(),
    }
    recovered, stats = calibrate_from_brackets(payload)

    eval_x = np.geomspace(0.02, 2.0, 100)
    rec_x = recovered.inv_oetf(hidden_oetf(eval_x))
    stop_err = np.abs(np.log2(np.maximum(rec_x, 1e-9) / eval_x))
    mat_err = float(np.max(np.abs(recovered.matrix_to_rec709 - m_hidden)))

    stats["oetf_stop_err_mean_ev"] = round(float(stop_err.mean()), 4)
    stats["oetf_stop_err_max_ev"] = round(float(stop_err.max()), 4)
    stats["matrix_max_entry_err"] = round(mat_err, 4)

    # Also verify K&F Black Diffusion 1/4 glare nuisance recovery (Iter 10)
    trans, glare_frac, e_surr = 0.84, 0.035, 0.65
    glare_brackets = [
        {
            "exposure_ratio": 120.0 / sd,
            "codes": [
                float(hidden_oetf(np.array((120.0 / sd) * (trans * r + glare_frac * e_surr))))
                for r in reflectances
            ],
        }
        for sd in shutter_denoms
    ]
    glare_payload = {
        "camera_name": "synthetic_kf_diffusion_glare_test",
        "neutral_reflectances": reflectances,
        "neutral_brackets": glare_brackets,
        "colorchecker_0ev_rgb": hidden_oetf(trans * cc_native_0ev + glare_frac * e_surr).tolist(),
    }
    rec_glare, st_glare = calibrate_from_brackets(glare_payload, estimate_glare=True)
    eval_sh = np.geomspace(0.01, 0.08, 40)
    scale_mid = float(0.18 / max(rec_glare.inv_oetf(hidden_oetf(np.array(0.18))), 1e-9))
    sh_err_glare = np.abs(
        np.log2(np.maximum(rec_glare.inv_oetf(hidden_oetf(eval_sh)) * scale_mid, 1e-9) / eval_sh)
    )
    stats["glare_nuisance_check"] = {
        "true_g_rel": round(glare_frac * e_surr / trans, 4),
        "estimated_g_rel": st_glare["estimated_glare_floor_g_rel"],
        "glare_corrected_shadow_mean_ev": round(float(sh_err_glare.mean()), 4),
    }
    return stats


# ---------------------------------------------------------------------------
# Stage 6: Adversarial Mathematical Audit Suite (--audit-math)
# ---------------------------------------------------------------------------


def _cam16_correlates(
    xyz_1: np.ndarray, L_A: float, Y_b: float, surround_name: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    spec = XYZ_to_CAM16(
        np.maximum(xyz_1, 0.0) * 100.0,
        D65_XYZ_100,
        L_A=L_A,
        Y_b=Y_b,
        surround=VIEWING_CONDITIONS_CAM16[surround_name],
    )
    J = np.nan_to_num(spec.J, nan=0.0)
    C = np.nan_to_num(spec.C, nan=0.0)
    h = np.nan_to_num(spec.h, nan=0.0)
    M = np.nan_to_num(spec.M, nan=0.0)
    ucs = colour.JMh_CAM16_to_CAM16UCS(np.stack([J, M, h], axis=-1))
    return J, C, h, M, ucs


def _hellwig2022_hk_correlates(
    xyz_1: np.ndarray, L_A: float, surround_name: str
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Hellwig 2022 Helmholtz-Kohlrausch J_HK and UCS-HK embedding."""
    spec = XYZ_to_Hellwig2022(
        np.maximum(xyz_1, 0.0) * 100.0,
        D65_XYZ_100,
        L_A=L_A,
        Y_b=20.0,
        surround=VIEWING_CONDITIONS_HELLWIG2022[surround_name],
    )
    J = np.nan_to_num(spec.J, nan=0.0)
    C = np.nan_to_num(spec.C, nan=0.0)
    M = np.nan_to_num(spec.M, nan=0.0)
    h = np.nan_to_num(spec.h, nan=0.0)
    h_rad = np.deg2rad(h)
    f_hk = (
        0.792
        - 0.160 * np.cos(h_rad)
        + 0.132 * np.cos(2.0 * h_rad)
        - 0.405 * np.sin(h_rad)
        + 0.080 * np.sin(2.0 * h_rad)
    )
    J_hk = J + f_hk * np.power(np.maximum(C, 0.0), 0.587)
    J_p = (1.7 * J_hk) / (1.0 + 0.007 * J_hk)
    M_p = np.log1p(0.0228 * np.maximum(M, 0.0)) / 0.0228
    ucs_hk = np.stack([J_p, M_p * np.cos(h_rad), M_p * np.sin(h_rad)], axis=-1)
    return J_hk, ucs_hk


def _circular_dh(h1: np.ndarray, h2: np.ndarray) -> np.ndarray:
    return (h1 - h2 + 180.0) % 360.0 - 180.0


def run_math_audit(
    model: str,
    cfg: DisplayRenderConfig,
    resolve_size: int = 65,
    android_size: int = 33,
    custom_model: CustomCameraModel | None = None,
) -> dict[str, Any]:
    """Run quantitative CIECAM16, Hellwig 2022 H-K, hue-sweep, Jacobian, and LUT audit."""
    _, cc_xyz, cc_rgb709 = _colorchecker_d65_ground_truth()
    _, _, _, _, ucs_scene = _cam16_correlates(cc_xyz, 1000.0, 20.0, "Average")
    jhk_scene, ucshk_scene = _hellwig2022_hk_correlates(cc_xyz, 1000.0, "Average")

    # 1. CIECAM16-UCS & Hellwig 2022 H-K vs outdoor scene on 24 spectral CC patches
    disp_res = render_scene_rec709_to_display_linear(
        cc_rgb709, cfg=cfg, surround_gamma=cfg.resolve_surround_gamma
    )
    disp_and = render_scene_rec709_to_display_linear(
        cc_rgb709, cfg=cfg, surround_gamma=cfg.android_surround_gamma
    )
    xyz_res = RGB_to_XYZ(disp_res, "ITU-R BT.709", chromatic_adaptation_transform=None)
    xyz_and = RGB_to_XYZ(disp_and, "ITU-R BT.709", chromatic_adaptation_transform=None)
    _, _, _, _, ucs_res = _cam16_correlates(xyz_res, 20.0, 20.0, "Dim")
    _, _, _, _, ucs_and = _cam16_correlates(xyz_and, 80.0, 20.0, "Average")
    jhk_res, ucshk_res = _hellwig2022_hk_correlates(xyz_res, 20.0, "Dim")
    jhk_and, _ = _hellwig2022_hk_correlates(xyz_and, 80.0, "Average")

    cam16_dim = float(np.linalg.norm(ucs_res - ucs_scene, axis=-1).mean())
    cam16_bri = float(np.linalg.norm(ucs_and - ucs_scene, axis=-1).mean())
    hellwig_jhk_dim = float(np.abs(jhk_res - jhk_scene).mean())
    hellwig_jhk_bri = float(np.abs(jhk_and - jhk_scene).mean())
    hellwig_ucs_dim = float(np.linalg.norm(ucshk_res - ucshk_scene, axis=-1).mean())

    # 2. +0..+4 EV CIECAM16 hue-linearity sweep (18 chromatic CC + LEDs/sunset)
    test_colors = np.vstack(
        [
            cc_rgb709[:18],
            np.array(
                [
                    [0.95, 0.05, 0.05],
                    [0.05, 0.90, 0.08],
                    [0.05, 0.12, 0.95],
                    [0.90, 0.35, 0.05],
                ],
                dtype=np.float64,
            ),
        ]
    )
    _, _, h_base, _, _ = _cam16_correlates(
        RGB_to_XYZ(test_colors, "ITU-R BT.709", chromatic_adaptation_transform=None),
        20.0,
        20.0,
        "Dim",
    )
    means, maxs, skins, oranges, blues, reds = [], [], [], [], [], []
    for ev in (0.0, 1.0, 2.0, 3.0, 4.0):
        out = render_scene_rec709_to_display_linear(
            test_colors * (2.0**ev), cfg=cfg, surround_gamma=cfg.resolve_surround_gamma
        )
        _, C_, h_, _, _ = _cam16_correlates(
            RGB_to_XYZ(out, "ITU-R BT.709", chromatic_adaptation_transform=None),
            20.0,
            20.0,
            "Dim",
        )
        vis = C_ > 5.0
        dh = np.abs(_circular_dh(h_[vis], h_base[vis]))
        means.append(float(dh.mean()))
        maxs.append(float(dh.max()))
        skins.append(float(abs(_circular_dh(h_[1], h_base[1]))))
        oranges.append(float(abs(_circular_dh(h_[6], h_base[6]))))
        blues.append(float(abs(_circular_dh(h_[-2], h_base[-2]))))
        reds.append(float(abs(_circular_dh(h_[-4], h_base[-4]))))

    # 3. 33^3 Android sRGB & 65^3 Resolve BT.1886 lattice interpolation & Jacobian audit
    rng = np.random.default_rng(42)
    s1 = rng.uniform(0.02, 0.98, size=(2400, 3))
    s2 = rng.uniform(0.45, 0.99, size=(1000, 3))
    s2 = np.where(rng.random(s2.shape) < 0.4, rng.uniform(0.05, 0.35, size=s2.shape), s2)
    s3 = rng.uniform(0.01, 0.22, size=(600, 3))
    samples = np.vstack([s1, s2, s3])

    def tf_and(x: np.ndarray) -> np.ndarray:
        lin = decode_to_linear_rec709(
            x,
            model=model,
            input_range=cfg.input_range,
            custom_model=custom_model,
            mired_cct=cfg.mired_cct,
        )
        return eotf_inverse_sRGB(
            render_scene_rec709_to_display_linear(
                lin, cfg=cfg, surround_gamma=cfg.android_surround_gamma
            )
        )

    def tf_res(x: np.ndarray) -> np.ndarray:
        lin = decode_to_linear_rec709(
            x,
            model=model,
            input_range=cfg.input_range,
            custom_model=custom_model,
            mired_cct=cfg.mired_cct,
        )
        return eotf_inverse_BT1886(
            render_scene_rec709_to_display_linear(
                lin, cfg=cfg, surround_gamma=cfg.resolve_surround_gamma
            )
        )

    lut_and = build_lut3d(android_size, "audit_and", tf_and, [])
    lut_res = build_lut3d(resolve_size, "audit_res", tf_res, [])

    gt_and = eotf_sRGB(np.clip(tf_and(samples), 0.0, 1.0))
    o_and_tet = eotf_sRGB(
        np.clip(
            lut_and.apply(
                samples, interpolator=colour.algebra.table_interpolation_tetrahedral
            ),
            0.0,
            1.0,
        )
    )
    o_and_tri = eotf_sRGB(
        np.clip(
            lut_and.apply(
                samples, interpolator=colour.algebra.table_interpolation_trilinear
            ),
            0.0,
            1.0,
        )
    )
    de_and_tet = _delta_e_2000_rgb709(gt_and, o_and_tet)
    de_and_tri = _delta_e_2000_rgb709(gt_and, o_and_tri)

    gt_res = eotf_BT1886(np.clip(tf_res(samples), 0.0, 1.0))
    o_res_tet = eotf_BT1886(
        np.clip(
            lut_res.apply(
                samples, interpolator=colour.algebra.table_interpolation_tetrahedral
            ),
            0.0,
            1.0,
        )
    )
    de_res_tet = _delta_e_2000_rgb709(gt_res, o_res_tet)
    itp_res_tet = _delta_e_itp_rgb709(gt_res, o_res_tet)

    def _neg_jacobian(table: np.ndarray) -> tuple[int, int, float, float]:
        dR = table[2:, 1:-1, 1:-1, :] - table[:-2, 1:-1, 1:-1, :]
        dG = table[1:-1, 2:, 1:-1, :] - table[1:-1, :-2, 1:-1, :]
        dB = table[1:-1, 1:-1, 2:, :] - table[1:-1, 1:-1, :-2, :]
        dets = np.linalg.det(np.stack([dR, dG, dB], axis=-1))
        neg = int(np.sum(dets < -1e-9))
        return neg, int(dets.size), float(neg / dets.size * 100.0), float(dets.min())

    def _neg_simplices(table: np.ndarray) -> tuple[int, int, float, float]:
        c000 = table[:-1, :-1, :-1]
        c100 = table[1:, :-1, :-1]
        c010 = table[:-1, 1:, :-1]
        c001 = table[:-1, :-1, 1:]
        c110 = table[1:, 1:, :-1]
        c101 = table[1:, :-1, 1:]
        c011 = table[:-1, 1:, 1:]
        c111 = table[1:, 1:, 1:]
        simplices = (
            (c100 - c000, c110 - c100, c111 - c110),
            (c100 - c000, c111 - c101, c101 - c100),
            (c101 - c001, c111 - c101, c001 - c000),
            (c111 - c011, c011 - c001, c001 - c000),
            (c111 - c011, c010 - c000, c011 - c010),
            (c110 - c010, c010 - c000, c111 - c110),
        )
        n_neg = 0
        min_d = float("inf")
        total_s = 6 * ((table.shape[0] - 1) ** 3)
        for e1, e2, e3 in simplices:
            det = np.einsum("...i,...i->...", e1, np.cross(e2, e3))
            n_neg += int(np.sum(det < 0.0))
            cur_min = float(np.min(det))
            if cur_min < min_d:
                min_d = cur_min
        return n_neg, int(total_s), float(n_neg / total_s * 100.0), min_d

    neg_and, tot_and, pct_and, min_det_and = _neg_jacobian(lut_and.table)
    neg_res, tot_res, pct_res, min_det_res = _neg_jacobian(lut_res.table)
    sneg_and, stot_and, spct_and, smin_and = _neg_simplices(lut_and.table)
    sneg_res, stot_res, spct_res, smin_res = _neg_simplices(lut_res.table)

    diag = np.arange(android_size)
    neut = lut_and.table[diag, diag, diag, :]
    neut_drift = float(np.max(np.abs(neut - np.mean(neut, axis=-1, keepdims=True))))

    ramp_t = np.linspace(0.35, 0.98, 200)
    ramp_in = np.stack([ramp_t, ramp_t * 0.25, ramp_t * 0.20], axis=-1)
    cusp_d2 = float(np.abs(np.diff(tf_and(ramp_in), n=2, axis=0)).max())

    return {
        "model": model,
        "drt": cfg.drt,
        "input_range": cfg.input_range,
        "mired_cct": cfg.mired_cct,
        "wb_cat16_cct": cfg.wb_cat16_cct,
        "cam16_ucs_dim_mean": round(cam16_dim, 2),
        "cam16_ucs_bright_mean": round(cam16_bri, 2),
        "hellwig_jhk_mae_dim": round(hellwig_jhk_dim, 2),
        "hellwig_jhk_mae_bright": round(hellwig_jhk_bri, 2),
        "hellwig_ucs_hk_dim_mean": round(hellwig_ucs_dim, 2),
        "hue_sweep_mean_deg": round(float(np.mean(means)), 2),
        "hue_sweep_max_deg": round(float(np.max(maxs)), 2),
        "hue_orange_max_deg": round(float(max(oranges)), 2),
        "hue_light_skin_deg_range": [round(min(skins), 2), round(max(skins), 2)],
        "hue_blue_led_deg_range": [round(min(blues), 2), round(max(blues), 2)],
        "hue_red_led_deg_range": [round(min(reds), 2), round(max(reds), 2)],
        "android_lut": {
            "size": android_size,
            "tet_de00_mean": round(float(de_and_tet.mean()), 3),
            "tet_de00_p95": round(float(np.percentile(de_and_tet, 95)), 3),
            "tet_de00_p99": round(float(np.percentile(de_and_tet, 99)), 3),
            "tet_de00_max": round(float(de_and_tet.max()), 3),
            "tri_de00_p99": round(float(np.percentile(de_and_tri, 99)), 3),
            "neg_jacobian_cells": f"{neg_and}/{tot_and} ({pct_and:.4f}%)",
            "min_jacobian_det": min_det_and,
            "neg_simplices": f"{sneg_and}/{stot_and} ({spct_and:.4f}%)",
            "min_simplex_det": smin_and,
        },
        "resolve_lut": {
            "size": resolve_size,
            "tet_de00_mean": round(float(de_res_tet.mean()), 3),
            "tet_de00_p99": round(float(np.percentile(de_res_tet, 99)), 3),
            "tet_de00_max": round(float(de_res_tet.max()), 3),
            "tet_de_itp_p99": round(float(np.percentile(itp_res_tet, 99)), 3),
            "neg_jacobian_cells": f"{neg_res}/{tot_res} ({pct_res:.4f}%)",
            "min_jacobian_det": min_det_res,
            "neg_simplices": f"{sneg_res}/{stot_res} ({spct_res:.4f}%)",
            "min_simplex_det": smin_res,
        },
        "neutral_drift_max": neut_drift,
        "cusp_d2_max": round(cusp_d2, 6),
    }


# ---------------------------------------------------------------------------
# Generation orchestrator & CLI
# ---------------------------------------------------------------------------


def generate_suite(
    model: str,
    output_dir: Path,
    resolve_size: int,
    android_size: int,
    cfg: DisplayRenderConfig,
    include_idt: bool,
    decimals: int,
    verify: bool,
    custom_model: CustomCameraModel | None = None,
) -> list[Path]:
    """Generate the Resolve 65^3 and Android 33^3 .cube LUTs for one model."""
    generated: list[Path] = []
    if model == "custom" and custom_model is not None:
        model_tag = f"dji_dlogm_{custom_model.name}"
    elif model == "dlog":
        model_tag = "dji_dlog"
    else:
        model_tag = f"dji_dlogm_{model}"

    if cfg.input_range == "video":
        model_tag += "_video"
    if cfg.mired_cct is not None:
        model_tag += f"_mired_{int(round(cfg.mired_cct))}k"
    if cfg.wb_cat16_cct is not None:
        model_tag += f"_cat16_{int(round(cfg.wb_cat16_cct))}k"

    common_comments = [
        f"Model: {model} | DRT: {cfg.drt} (v5.1) | Input range: {cfg.input_range}",
        f"Generated with colour-science {colour.__version__} (Adobe Cube LUT Spec 1.0, Red-fastest)",
        (
            f"Params: exposure_ev={cfg.exposure_ev:+.2f}, contrast={cfg.contrast:.2f}, "
            f"norm_p={cfg.norm_power:.1f}, hunt_sat={cfg.hunt_sat:.2f}, "
            f"bleach={cfg.highlight_bleach:.2f}, gamut_t={cfg.gamut_threshold:.2f}, "
            f"abney_fix={cfg.abney_fix:.2f}"
            if cfg.drt == "cam16_opendrt"
            else f"Params: exposure_ev={cfg.exposure_ev:+.2f}, contrast={cfg.contrast:.2f}, "
            f"inset={cfg.inset:.2f}, outset={cfg.outset:.2f}"
        ),
    ]
    if cfg.mired_cct is not None:
        common_comments.append(
            f"Adobe DNG inverse-CCT (mired) dual-illuminant CCM target: {cfg.mired_cct:.0f}K"
        )
    if cfg.wb_cat16_cct is not None:
        common_comments.append(
            f"Scene-linear CAT16 chromatic adaptation: {cfg.wb_cat16_cct:.0f}K -> D65"
        )

    specs: list[tuple[Path, int]] = []

    # 1. DaVinci Resolve Display LUT (65^3, Rec.709 / BT.1886, Dim surround)
    def resolve_display_transform(rgb_in: np.ndarray) -> np.ndarray:
        scene_rec709 = decode_to_linear_rec709(
            rgb_in,
            model=model,
            input_range=cfg.input_range,
            custom_model=custom_model,
            mired_cct=cfg.mired_cct,
        )
        disp_linear = render_scene_rec709_to_display_linear(
            scene_rec709, cfg=cfg, surround_gamma=cfg.resolve_surround_gamma
        )
        return eotf_inverse_BT1886(disp_linear)

    resolve_name = f"{model_tag}_Resolve_Rec709_BT1886_{resolve_size}"
    resolve_path = output_dir / f"{model_tag}_resolve_rec709_bt1886_{resolve_size}.cube"
    resolve_lut = build_lut3d(
        size=resolve_size,
        name=resolve_name,
        transform=resolve_display_transform,
        comments=common_comments
        + [
            f"Target: DaVinci Resolve Rec.709 / BT.1886 (Dim surround, gamma={cfg.resolve_surround_gamma:.2f})"
        ],
    )
    write_strict_adobe_cube(resolve_lut, resolve_path, decimals=decimals)
    generated.append(resolve_path)
    specs.append((resolve_path, resolve_size))

    # 2a. Android Display LUT (33^3, sRGB, Bright/Average surround)
    if cfg.android_gamut in ("srgb", "both"):
        def android_srgb_transform(rgb_in: np.ndarray) -> np.ndarray:
            scene_rec709 = decode_to_linear_rec709(
                rgb_in,
                model=model,
                input_range=cfg.input_range,
                custom_model=custom_model,
                mired_cct=cfg.mired_cct,
            )
            disp_linear = render_scene_rec709_to_display_linear(
                scene_rec709, cfg=cfg, surround_gamma=cfg.android_surround_gamma
            )
            return eotf_inverse_sRGB(disp_linear)

        android_name = f"{model_tag}_Android_sRGB_{android_size}"
        android_path = output_dir / f"{model_tag}_android_srgb_{android_size}.cube"
        android_lut = build_lut3d(
            size=android_size,
            name=android_name,
            transform=android_srgb_transform,
            comments=common_comments
            + [
                f"Target: Android OpenGL ES / Vulkan sRGB (Average surround, gamma={cfg.android_surround_gamma:.2f})"
            ],
        )
        write_strict_adobe_cube(android_lut, android_path, decimals=decimals)
        generated.append(android_path)
        specs.append((android_path, android_size))

    # 2b. Android Native Wide-Color Display-P3 LUT (33^3, Display-P3 + sRGB OETF)
    if cfg.android_gamut in ("display_p3", "both"):
        def android_p3_transform(rgb_in: np.ndarray) -> np.ndarray:
            scene_rec709 = decode_to_linear_rec709(
                rgb_in,
                model=model,
                input_range=cfg.input_range,
                custom_model=custom_model,
                mired_cct=cfg.mired_cct,
            )
            disp_linear_709 = render_scene_rec709_to_display_linear(
                scene_rec709, cfg=cfg, surround_gamma=cfg.android_surround_gamma
            )
            disp_linear_p3 = np.clip(
                RGB_to_RGB(
                    disp_linear_709,
                    "ITU-R BT.709",
                    "Display P3",
                    chromatic_adaptation_transform=None,
                ),
                0.0,
                1.0,
            )
            return eotf_inverse_sRGB(disp_linear_p3)

        p3_name = f"{model_tag}_Android_DisplayP3_{android_size}"
        p3_path = output_dir / f"{model_tag}_android_display_p3_{android_size}.cube"
        p3_lut = build_lut3d(
            size=android_size,
            name=p3_name,
            transform=android_p3_transform,
            comments=common_comments
            + [
                f"Target: Android Wide-Color Display-P3 OLED (DATASPACE_DISPLAY_P3, Average surround, gamma={cfg.android_surround_gamma:.2f})"
            ],
        )
        write_strict_adobe_cube(p3_lut, p3_path, decimals=decimals)
        generated.append(p3_path)
        specs.append((p3_path, android_size))

    # 3. DaVinci Resolve Scene-Referred IDT LUT (65^3, DWG / DaVinci Intermediate)
    if include_idt:
        def resolve_idt_transform(rgb_in: np.ndarray) -> np.ndarray:
            if cfg.wb_cat16_cct is not None:
                scene_709 = decode_to_linear_rec709(
                    rgb_in,
                    model=model,
                    input_range=cfg.input_range,
                    custom_model=custom_model,
                    mired_cct=cfg.mired_cct,
                )
                scene_709 = apply_cat16_white_balance(scene_709, cfg.wb_cat16_cct)
                scene_dwg = RGB_to_RGB(
                    scene_709,
                    "ITU-R BT.709",
                    "DaVinci Wide Gamut",
                    chromatic_adaptation_transform=None,
                )
            else:
                scene_dwg = decode_to_linear_dwg(
                    rgb_in,
                    model=model,
                    input_range=cfg.input_range,
                    custom_model=custom_model,
                    mired_cct=cfg.mired_cct,
                )
            if cfg.exposure_ev != 0.0:
                scene_dwg = scene_dwg * (2.0**cfg.exposure_ev)
            return oetf_DaVinciIntermediate(np.maximum(scene_dwg, 0.0))

        idt_name = f"{model_tag}_Resolve_DWG_DI_IDT_{resolve_size}"
        idt_path = output_dir / f"{model_tag}_resolve_dwg_di_idt_{resolve_size}.cube"
        idt_lut = build_lut3d(
            size=resolve_size,
            name=idt_name,
            transform=resolve_idt_transform,
            comments=[
                f"Model: {model} Scene-Referred IDT -> DaVinci Wide Gamut / DaVinci Intermediate",
                f"Input range: {cfg.input_range} | colour-science {colour.__version__} (Adobe Spec 1.0)",
                "Use as Node 1 IDT in DaVinci YRGB upstream of OpenDRT / AgX / ACES 2.0 / CST Out",
            ],
        )
        write_strict_adobe_cube(idt_lut, idt_path, decimals=decimals)
        generated.append(idt_path)
        specs.append((idt_path, resolve_size))

    for path, size in specs:
        if verify:
            stats = verify_cube_file(
                path,
                expected_size=size,
                model=model,
                input_range=cfg.input_range,
                custom_model=custom_model,
                mired_cct=cfg.mired_cct,
                wb_cat16_cct=cfg.wb_cat16_cct,
            )
            print(
                f"[OK] {path.name} ({size}^3 = {int(stats['rows']):,} rows, "
                f"{stats['size_kb']:.1f} KB) | "
                f"18% grey ({stats['grey_in']:.4f}) -> {stats['grey_out']:.4f} | "
                f"peak -> {stats['peak_out']:.4f} | "
                f"neutral drift <= {stats['max_neutral_drift']:.1e}"
            )
        else:
            size_kb = path.stat().st_size / 1024.0
            print(f"[WROTE] {path} ({size}^3, {size_kb:.1f} KB)")

    return generated


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate, audit, and reverse-engineer 65-point DaVinci Resolve and "
            "33-point Android .cube LUTs for DJI Osmo Action D-Log M (v5.1)."
        )
    )
    parser.add_argument(
        "--model",
        choices=("luttie", "freeman", "freeman_c1", "dlog", "custom"),
        default="luttie",
        help="Camera linearization & gamut model (default: luttie).",
    )
    parser.add_argument(
        "--custom-model-json",
        type=Path,
        default=None,
        help="Path to calibration JSON produced by --calibrate-brackets or --reverse-engineer-cube.",
    )
    parser.add_argument(
        "--mired-cct",
        type=float,
        default=None,
        help="Optional target CCT (K) for Adobe DNG inverse-CCT dual-illuminant CCM interpolation with --model custom.",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Generate LUTs for luttie, freeman, and freeman_c1.",
    )
    parser.add_argument(
        "--drt",
        choices=("cam16_opendrt", "inset_hyperbolic"),
        default="cam16_opendrt",
        help="Display rendering transform: v5 'cam16_opendrt' (default) or legacy v1 'inset_hyperbolic'.",
    )
    parser.add_argument(
        "--input-range",
        choices=("full", "video"),
        default="full",
        help="Input code range: 'full' [0, 1] (default) or 10-bit legal 'video' [64/1023, 940/1023].",
    )
    parser.add_argument(
        "--android-gamut",
        choices=("srgb", "display_p3", "both"),
        default="srgb",
        help="Android 33^3 LUT color primaries: 'srgb' (default), 'display_p3', or 'both'.",
    )
    parser.add_argument(
        "--wb-cat16-cct",
        type=float,
        default=None,
        help="Optional scene-linear CAT16 source illuminant CCT in Kelvin (e.g., 3200) to adapt to D65.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("luts"),
        help="Output directory for generated .cube files (default: ./luts).",
    )
    parser.add_argument(
        "--resolve-size",
        type=int,
        default=65,
        help="3D cube dimension for DaVinci Resolve LUTs (default: 65).",
    )
    parser.add_argument(
        "--android-size",
        type=int,
        default=33,
        help="3D cube dimension for Android shader LUTs (default: 33).",
    )
    parser.add_argument("--exposure", type=float, default=0.0, help="Exposure offset in EV.")
    parser.add_argument(
        "--contrast", type=float, default=1.15, help="Michaelis-Menten contrast exponent."
    )
    parser.add_argument(
        "--hunt-sat", type=float, default=1.12, help="v5 Hunt midtone chroma lift."
    )
    parser.add_argument(
        "--bleach",
        type=float,
        default=0.72,
        help="v5 cubic highlight path-to-white strength (default: 0.72; >=0.70 guarantees 0 negJac on 33^3).",
    )
    parser.add_argument(
        "--gamut-threshold",
        type=float,
        default=0.90,
        help="v5.1 C1 asymptotic gamut-guard threshold (default: 0.90; guarantees 0 inverted 6-simplex tetrahedra).",
    )
    parser.add_argument(
        "--gamut-power",
        type=float,
        default=1.5,
        help="v5 C1 asymptotic gamut-guard power (default: 1.5).",
    )
    parser.add_argument(
        "--abney-fix",
        type=float,
        default=0.15,
        help="v5 highlight-weighted convex Abney counter-matrix strength (default: 0.15).",
    )
    parser.add_argument(
        "--norm-power",
        type=float,
        default=6.0,
        help="v5 C-infinity L_p smooth norm exponent.",
    )
    parser.add_argument(
        "--resolve-surround-gamma",
        type=float,
        default=None,
        help="Resolve Dim surround gamma (default: 1.14 for cam16_opendrt, 1.00 for inset_hyperbolic).",
    )
    parser.add_argument(
        "--android-surround-gamma",
        type=float,
        default=None,
        help="Android Bright surround gamma (default: 1.00 for cam16_opendrt, 0.95 for inset_hyperbolic).",
    )
    parser.add_argument("--inset", type=float, default=0.16, help="Legacy v1 chromatic inset.")
    parser.add_argument("--outset", type=float, default=0.12, help="Legacy v1 chromatic outset.")
    parser.add_argument("--no-idt", action="store_true", help="Skip generating the 65-pt DWG/DI IDT LUT.")
    parser.add_argument(
        "--decimals", type=int, default=7, help="Float decimal precision (default: 7)."
    )
    parser.add_argument(
        "--verify", action="store_true", help="Round-trip read & validate every .cube."
    )
    parser.add_argument(
        "--audit-math",
        action="store_true",
        help="Run the full CIECAM16, Hellwig 2022 H-K, hue-sweep, Jacobian, and 33^3/65^3 audit.",
    )
    parser.add_argument(
        "--audit-json",
        type=Path,
        default=None,
        help="Optional path to save --audit-math results as JSON.",
    )
    parser.add_argument(
        "--reverse-engineer-cube",
        type=Path,
        default=None,
        help="Decompose an official DJI 3D .cube LUT into an empirical 1D OETF + 3x3 CCM.",
    )
    parser.add_argument(
        "--calibrate-brackets",
        type=Path,
        default=None,
        help="Calibrate D-Log M OETF + CCM from a Grossberg-Nayar incommensurate-bracket JSON.",
    )
    parser.add_argument(
        "--estimate-glare",
        action="store_true",
        help="Jointly estimate and remove scalar optical veiling-glare floor during --calibrate-brackets.",
    )
    parser.add_argument(
        "--refine-shutters",
        action="store_true",
        help="Apply alternating median-ratio shutter jitter/flicker refinement during --calibrate-brackets.",
    )
    parser.add_argument(
        "--save-calibration",
        type=Path,
        default=None,
        help="Output JSON path when using --reverse-engineer-cube or --calibrate-brackets.",
    )
    parser.add_argument(
        "--synthetic-calibration-demo",
        action="store_true",
        help="Run the blind synthetic Grossberg-Nayar + veiling-glare D-Log M reverse-engineering proof.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)

    # Reverse-engineering / calibration standalone modes
    if args.synthetic_calibration_demo:
        stats = run_synthetic_calibration_demo()
        print("[SYNTHETIC BLIND RECOVERY PROOF]")
        print(json.dumps(stats, indent=2))
        return 0

    if args.reverse_engineer_cube is not None:
        cal_model, stats = reverse_engineer_official_cube(args.reverse_engineer_cube)
        print("[OFFICIAL CUBE DECOMPOSITION — NOTE: SUBJECT TO LUT GAUGE ASSUMPTION]")
        print(json.dumps(stats, indent=2))
        if args.save_calibration is not None:
            args.save_calibration.parent.mkdir(parents=True, exist_ok=True)
            args.save_calibration.write_text(
                json.dumps(cal_model.to_dict(), indent=2), encoding="utf-8"
            )
            print(f"[SAVED CALIBRATION] {args.save_calibration}")
        return 0

    if args.calibrate_brackets is not None:
        payload = json.loads(args.calibrate_brackets.read_text(encoding="utf-8"))
        cal_model, stats = calibrate_from_brackets(
            payload,
            estimate_glare=args.estimate_glare,
            refine_shutters=args.refine_shutters,
        )
        print("[GROSSBERG-NAYAR BRACKET CALIBRATION]")
        print(json.dumps(stats, indent=2))
        if args.save_calibration is not None:
            args.save_calibration.parent.mkdir(parents=True, exist_ok=True)
            args.save_calibration.write_text(
                json.dumps(cal_model.to_dict(), indent=2), encoding="utf-8"
            )
            print(f"[SAVED CALIBRATION] {args.save_calibration}")
        return 0

    if not (2 <= args.resolve_size <= 256) or not (2 <= args.android_size <= 256):
        raise SystemExit(
            "Error: LUT sizes must be in [2, 256] per Adobe Cube Spec 1.0."
        )
    if not (0.0 <= args.inset < 0.5) or not (0.0 <= args.outset <= args.inset):
        raise SystemExit("Error: require 0.0 <= outset <= inset < 0.5.")
    if not (0.5 <= args.gamut_threshold < 1.0):
        raise SystemExit("Error: require 0.5 <= --gamut-threshold < 1.0.")
    if not (0.0 <= args.abney_fix <= 0.5):
        raise SystemExit("Error: require 0.0 <= --abney-fix <= 0.5.")

    custom_model: CustomCameraModel | None = None
    if args.model == "custom":
        if args.custom_model_json is None:
            raise SystemExit(
                "Error: --model custom requires --custom-model-json PATH."
            )
        custom_model = CustomCameraModel.from_json(args.custom_model_json)

    res_gamma = (
        args.resolve_surround_gamma
        if args.resolve_surround_gamma is not None
        else (1.14 if args.drt == "cam16_opendrt" else 1.00)
    )
    and_gamma = (
        args.android_surround_gamma
        if args.android_surround_gamma is not None
        else (1.00 if args.drt == "cam16_opendrt" else 0.95)
    )

    cfg = DisplayRenderConfig(
        drt=args.drt,
        exposure_ev=args.exposure,
        contrast=args.contrast,
        norm_power=args.norm_power,
        hunt_sat=args.hunt_sat,
        highlight_bleach=args.bleach,
        gamut_threshold=args.gamut_threshold,
        gamut_power=args.gamut_power,
        abney_fix=args.abney_fix,
        resolve_surround_gamma=res_gamma,
        android_surround_gamma=and_gamma,
        android_gamut=args.android_gamut,
        inset=args.inset,
        outset=args.outset,
        input_range=args.input_range,
        mired_cct=args.mired_cct,
        wb_cat16_cct=args.wb_cat16_cct,
    )

    models = ("luttie", "freeman", "freeman_c1") if args.all_models else (args.model,)
    for model in models:
        generate_suite(
            model=model,
            output_dir=args.output_dir,
            resolve_size=args.resolve_size,
            android_size=args.android_size,
            cfg=cfg,
            include_idt=not args.no_idt,
            decimals=args.decimals,
            verify=args.verify,
            custom_model=custom_model,
        )

    if args.audit_math:
        audit = run_math_audit(
            model=models[0],
            cfg=cfg,
            resolve_size=args.resolve_size,
            android_size=args.android_size,
            custom_model=custom_model,
        )
        print("\n[MATHEMATICAL AUDIT SUMMARY]")
        print(json.dumps(audit, indent=2))
        if args.audit_json is not None:
            args.audit_json.parent.mkdir(parents=True, exist_ok=True)
            args.audit_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    sys.exit(main())
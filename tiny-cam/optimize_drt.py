#!/usr/bin/env python3
"""Iteration 2 Pareto parameter sweeper for tiny-cam bounded RAW DRT.

Sweeps (contrast, flare, surround_gamma) across W in (1.40, 1.80, 2.40) and
prints only candidates passing the hard geometric + perceptual gates.
"""

from __future__ import annotations

import itertools
import warnings

import colour
from colour.appearance import (
    VIEWING_CONDITIONS_HELLWIG2022,
    XYZ_to_Hellwig2022,
)
from colour.models import RGB_to_XYZ, eotf_sRGB
import numpy as np

from audit_tinycam_color import (
    CC24_SRGB,
    D65_XYZ_100,
    cam16_ucs,
    check_lattice_geometry,
    render_raw_drt_v096,
)

warnings.filterwarnings("ignore", category=colour.utilities.ColourUsageWarning)

CONTRASTS = (1.10, 1.15, 1.18)
FLARES = (0.000, 0.004, 0.007, 0.010)
SURROUND_GAMMAS = (1.00, 1.05, 1.08, 1.12, 1.14, 1.18)
WHITES = (1.40, 1.80, 2.40)


def eval_candidate(contrast: float, flare: float, sg: float) -> dict:
    cc_lin = eotf_sRGB(CC24_SRGB)
    cc_xyz_ref = RGB_to_XYZ(cc_lin, "sRGB") * 100.0
    ucs_ref, h_ref = cam16_ucs(cc_xyz_ref, 1000.0, "Average")
    hell_ref = XYZ_to_Hellwig2022(
        cc_xyz_ref, D65_XYZ_100, 1000.0, 20.0, VIEWING_CONDITIONS_HELLWIG2022["Average"]
    )

    dims, bris, jhks, h_means, h_maxs = [], [], [], [], []
    for w_norm in WHITES:
        disp_lin = render_raw_drt_v096(
            cc_lin, w_norm=w_norm, contrast=contrast, flare=flare, surround_gamma=sg, encode_srgb_out=False
        )
        disp_xyz = RGB_to_XYZ(disp_lin, "sRGB") * 100.0
        ucs_dim, _ = cam16_ucs(disp_xyz, 20.0, "Dim")
        ucs_bri, _ = cam16_ucs(disp_xyz, 80.0, "Average")
        dims.append(float(np.mean(np.linalg.norm(ucs_dim - ucs_ref, axis=-1))))
        bris.append(float(np.mean(np.linalg.norm(ucs_bri - ucs_ref, axis=-1))))

        hell_bri = XYZ_to_Hellwig2022(
            disp_xyz, D65_XYZ_100, 80.0, 20.0, VIEWING_CONDITIONS_HELLWIG2022["Average"]
        )
        jhks.append(float(np.mean(np.abs(hell_bri.J_HK - hell_ref.J_HK))))

        h_diffs = []
        for ev in (0.0, 1.0, 2.0, 3.0):
            ev_lin = render_raw_drt_v096(
                cc_lin[:18] * (2.0 ** ev),
                w_norm=w_norm,
                contrast=contrast,
                flare=flare,
                surround_gamma=sg,
                encode_srgb_out=False,
            )
            ev_xyz = RGB_to_XYZ(ev_lin, "sRGB") * 100.0
            _, h_ev = cam16_ucs(ev_xyz, 80.0, "Average")
            h_diffs.append(np.abs(((h_ev - h_ref[:18]) + 180.0) % 360.0 - 180.0))
        h_all = np.concatenate(h_diffs)
        h_means.append(float(h_all.mean()))
        h_maxs.append(float(h_all.max()))

    return {
        "c": contrast,
        "fl": flare,
        "sg": sg,
        "dim_max": max(dims),
        "bri_max": max(bris),
        "jhk_max": max(jhks),
        "hue_mean_max": max(h_means),
        "hue_max": max(h_maxs),
    }


def verify_geometry(contrast: float, flare: float, sg: float) -> tuple[int, int, float]:
    grid = np.linspace(0.0, 1.0, 33)
    b_g, g_g, r_g = np.meshgrid(grid, grid, grid, indexing="ij")
    cube_in = np.stack([r_g, g_g, b_g], axis=-1)
    worst_neg, worst_inv, min_det = 0, 0, float("inf")
    for w_norm in WHITES:
        out = render_raw_drt_v096(
            cube_in, w_norm=w_norm, contrast=contrast, flare=flare, surround_gamma=sg, encode_srgb_out=True
        )
        neg_jac, _, det_m, inv_tets, _ = check_lattice_geometry(out)
        worst_neg = max(worst_neg, neg_jac)
        worst_inv = max(worst_inv, inv_tets)
        min_det = min(min_det, det_m)
    return worst_neg, worst_inv, min_det


def main() -> None:
    results = [eval_candidate(c, fl, sg) for c, fl, sg in itertools.product(CONTRASTS, FLARES, SURROUND_GAMMAS)]
    # Sort by combined worst-case perceptual error across W=1.40..2.40
    results.sort(key=lambda r: (r["bri_max"] + r["jhk_max"] + 0.1 * r["hue_max"]))

    print("=== TOP 8 CANDIDATES (worst-case across W in {1.40, 1.80, 2.40}) ===")
    print(f"{'c':>4s} {'fl':>5s} {'sg':>4s} | {'dim':>5s} {'bri':>5s} {'J_HK':>5s} {'hMean':>5s} {'hMax':>6s} | {'gate?':>5s}")
    for r in results[:8]:
        ok = (
            r["dim_max"] <= 8.0
            and r["bri_max"] <= 6.5
            and r["jhk_max"] <= 3.5
            and r["hue_mean_max"] <= 3.5
            and r["hue_max"] <= 12.0
        )
        print(
            f"{r['c']:4.2f} {r['fl']:5.3f} {r['sg']:4.2f} | {r['dim_max']:5.2f} {r['bri_max']:5.2f} "
            f"{r['jhk_max']:5.2f} {r['hue_mean_max']:5.2f} {r['hue_max']:6.2f} | {'PASS' if ok else 'fail':>5s}"
        )

    best = results[0]
    neg, inv, mdet = verify_geometry(best["c"], best["fl"], best["sg"])
    print(
        f"\nBEST: c={best['c']:.2f}, fl={best['fl']:.3f}, sg={best['sg']:.2f} "
        f"-> 33^3 negJac={neg}, invTet={inv}, min_det={mdet:.2e}"
    )

    # Also compare Iteration 0 baseline (v0.9.6: c=1.18, fl=0.010, sg=1.18)
    base = next(r for r in results if r["c"] == 1.18 and r["fl"] == 0.010 and r["sg"] == 1.18)
    print(
        f"BASE: c={base['c']:.2f}, fl={base['fl']:.3f}, sg={base['sg']:.2f} "
        f"-> dim={base['dim_max']:.2f} bri={base['bri_max']:.2f} J_HK={base['jhk_max']:.2f} "
        f"hMean={base['hue_mean_max']:.2f} hMax={base['hue_max']:.2f}"
    )


if __name__ == "__main__":
    main()

"""Select the requested quantity, check sufficiency and accept or reject it.

Concepts are kept separate in the output:

* precision      spread of repeated estimates within one frame (strips)
* repeatability  spread between independent frames (only if >1 frame given)
* resolution     pixel size and edge transition width
* method agreement  spread between edge definitions (systematic, reported)
* uncertainty    a combined *internal* estimate from the above. It does not
                 include instrument calibration error, which this software
                 cannot verify without a reference, so it is not accuracy.

Thresholds below are engineering choices for this project, documented in
VALIDATION_REPORT.md, not certified metrological limits.
"""

from __future__ import annotations

from math import sqrt
from typing import Any

import numpy as np

QUANTITIES = ("width", "gap", "adjacent_spacing", "unit_period")
SELECTORS = ("auto", "all", "min", "max")
SUBPIXEL_FLOOR_PX = 0.1  # assumed interpolation floor per edge pair (not measured)


def _population_value(pops: list[dict], selector: str, tol: float) -> tuple[float | None, str | None]:
    if not pops:
        return None, "No population was measured."
    values = [p["median_px"] for p in pops]
    if len(values) == 1 or selector in ("all",):
        weights = [p["n"] for p in pops]
        return float(np.average(values, weights=weights)), None
    if selector == "min":
        return float(min(values)), None
    if selector == "max":
        return float(max(values)), None
    spread = (max(values) - min(values)) / np.mean(values)
    if spread <= tol:
        return float(np.average(values, weights=[p["n"] for p in pops])), None
    return None, (
        f"{len(values)} distinct populations ({', '.join(f'{v:.2f}' for v in values)} px); "
        "the task does not say which one is requested."
    )


def _method_value(summary: dict | None, quantity: str, selector: str, tol: float) -> tuple[float | None, str | None]:
    if summary is None:
        return None, "method unavailable"
    if quantity == "width":
        return _population_value(summary["width_populations"], selector, tol)
    if quantity == "gap":
        return _population_value(summary["gap_populations"], selector, tol)
    if quantity == "unit_period":
        return summary.get("unit_period_px"), None
    return summary.get("adjacent_spacing_px"), None


def _strip_key(quantity: str, selector: str) -> str:
    if quantity == "gap":
        return {"min": "gap_min_px", "max": "gap_max_px"}.get(selector, "gap_px")
    return {"width": "width_px", "unit_period": "unit_period_px",
            "adjacent_spacing": "adjacent_spacing_px"}[quantity]


def decide(analysis: dict[str, Any], quantity: str, selector: str, tolerance_rel: float,
           pixel_m: float, frames: list[dict[str, Any]] | None = None,
           spectral_period_px: float | None = None,
           expected_bands_per_unit: int | None = None) -> dict[str, Any]:
    """Return a structured, SI-unit decision for one requested quantity."""
    if quantity not in QUANTITIES:
        raise ValueError(f"Unsupported quantity {quantity!r}.")
    if selector not in SELECTORS:
        raise ValueError(f"Unsupported selector {selector!r}.")
    tol = float(tolerance_rel)
    primary_name = analysis["primary_method"]
    methods = analysis["methods"]
    k = analysis["unit_cell"]["bands_per_unit"]
    quality = analysis["quality"]
    checks: list[dict[str, Any]] = []
    reasons: list[str] = []
    suggestions: list[str] = []

    def check(name: str, ok: bool, measured: Any, limit: Any, reason: str, suggest: str | None = None):
        checks.append({"check": name, "pass": bool(ok), "measured": measured, "limit": limit})
        if not ok:
            reasons.append(reason)
            if suggest:
                suggestions.append(suggest)

    value_px, why = _method_value(methods.get(primary_name), quantity, selector, tol)
    prim = methods.get(primary_name) or {}
    if quantity == "adjacent_spacing" and value_px is not None and (
        len(prim.get("gap_populations", [])) > 1 or len(prim.get("width_populations", [])) > 1
    ):
        value_px, why = None, (
            "Adjacent centre spacing alternates (repeat unit has several bands); "
            "the requested pitch definition is ambiguous. Unit period is reported separately."
        )
    if value_px is None:
        reasons.append(why or "Primary method gave no value.")
        if why and ("populations" in why or "ambiguous" in why):
            suggestions.append("clarify_definition")

    min_feature = quality["min_feature_px"]
    comb = analysis.get("comb")
    if comb is not None and quantity == "unit_period" and quality.get("min_width_px"):
        # Same-type pitch on a connectivity-identified comb: each centre is set
        # by the two edges of its own finger, so the sampling requirement is on
        # the finger width. A narrow gap only has to separate the fingers
        # (guaranteed by the connectivity labels); any bias of the edges facing
        # it is identical for every finger of one type and cancels in the
        # same-type difference.
        min_feature = quality["min_width_px"]
    check("sampling_min_feature_px", min_feature >= 8, round(min_feature, 2), 8,
          "Too few pixels across the narrowest feature.", "zoom_in")
    e1090 = quality.get("edge_10_90_px")
    check("edge_10_90_vs_feature", e1090 is not None and e1090 <= 0.35 * min_feature,
          None if e1090 is None else round(e1090, 2), round(0.35 * min_feature, 2),
          "Edges too broad relative to the features (defocus, astigmatism or interaction volume).",
          "refocus")
    check("bands_resolved", analysis["n_bands"] >= 4, analysis["n_bands"], 4,
          "Fewer than four complete bands.", "zoom_out")
    check("unit_cell_identified", k is not None, k, "1..4",
          "Band sequence is irregular; no repeat unit identified.", "reacquire")
    if comb is not None:
        check("connectivity_labels_consistent", bool(comb.get("labels_consistent")),
              comb.get("band_labels"), "alternating L/R",
              "Measured bands do not alternate between the two attachment sides "
              "(moving/fixed fingers not separated).", "zoom_in")
    if expected_bands_per_unit is not None and k is not None:
        # Task semantics: e.g. an interdigitated comb has moving + fixed
        # fingers (2 band types per repeat). A different repeat means the
        # wrong structure (k smaller) or merged/split bands (k larger).
        check("structure_matches_task", k == expected_bands_per_unit, k, expected_bands_per_unit,
              f"Repeat unit has {k} band type(s); the task defines {expected_bands_per_unit} "
              "(wrong structure, or bands merged/split at this resolution).",
              "zoom_in" if k > expected_bands_per_unit else "reselect_target")

    method_values: dict[str, float | None] = {}
    for name, summary in methods.items():
        method_values[name] = _method_value(summary, quantity, selector, tol)[0]

    agreement = None
    gate = analysis.get("gate_methods") or list(method_values)
    alternatives = {}
    rejected_offsets: dict[str, float] = {}
    if value_px is not None:
        others = [v for n, v in method_values.items()
                  if n != primary_name and n in gate and v is not None]
        # Alternative edge definitions (e.g. plateau-referenced edges on
        # rim-dominated SE profiles) measure a different quantity; their
        # offset is reported as an unvalidated systematic, not averaged in.
        alternatives = {n: (v - value_px) / value_px for n, v in method_values.items()
                        if n in (analysis.get("alternative_definitions") or []) and v is not None}
        rejected_offsets = {n: (v - value_px) / value_px for n, v in method_values.items()
                            if n in (analysis.get("rejected_definitions") or {}) and v is not None}
        if others:
            agreement = max(abs(v - value_px) for v in others) / value_px
            check("edge_definition_agreement_rel", agreement <= tol, round(agreement, 5), tol,
                  f"Edge-definition sensitivity {agreement:.2%} exceeds the {tol:.1%} tolerance.",
                  "reacquire_higher_mag")
        else:
            check("independent_methods_available", False, 0, 1,
                  "No independent method to cross-check the primary estimate.")

        strips = analysis["strip_repeatability"].get(_strip_key(quantity, selector), {})
        sd, n = strips.get("sd_px"), strips.get("n", 0)
        precision = None if sd is None else sd / value_px
        check("within_frame_precision_rel", precision is not None and precision <= tol / 2,
              None if precision is None else round(precision, 5), tol / 2,
              "Estimates vary too much along the bands.", "reacquire")

        summary = methods[primary_name]
        cv_key = "width_band_cv" if quantity == "width" else "gap_band_cv" if quantity == "gap" else None
        band_cv = summary.get(cv_key) if cv_key else None
        if cv_key:
            check("band_to_band_cv", band_cv is not None and band_cv <= max(3 * tol, 0.05),
                  None if band_cv is None else round(band_cv, 4), max(3 * tol, 0.05),
                  "Individual bands of one population differ strongly.", "reacquire")
            out_key = "width_outlier_bands" if quantity == "width" else "gap_outlier_bands"
            n_key = "n_widths" if quantity == "width" else "n_gaps"
            n_out, n_all = summary.get(out_key, 0), max(1, summary.get(n_key, 1))
            # Robust aggregation may drop a few irregular bands (e.g. at a
            # junction), but never a large share of the evidence.
            check("outlier_band_fraction", n_out / n_all <= 0.25, f"{n_out}/{n_all}", 0.25,
                  "Too many irregular bands were excluded as outliers.", "reacquire")

        pcc = analysis.get("pitch_cross_check")
        if pcc is not None and quantity == "unit_period":
            # Independent pitch estimators on the same overlap profile: the
            # autocorrelation peak (no edges at all) and each finger
            # population on its own (moving vs fixed, from connectivity).
            acf = pcc.get("acf_rel_diff")
            check("pitch_autocorrelation_agreement_rel", acf is not None and abs(acf) <= tol / 2,
                  None if acf is None else round(acf, 5), tol / 2,
                  "Autocorrelation and edge-centre pitch disagree.", "reacquire")
            lr = pcc.get("L_vs_R_rel_diff")
            check("pitch_same_type_populations_agree_rel", lr is not None and abs(lr) <= tol / 2,
                  None if lr is None else round(lr, 5), tol / 2,
                  "Moving and fixed finger populations give different pitches.", "reacquire")
        unit = summary.get("unit_period_px")
        if unit and k and spectral_period_px:
            # Independent check: the Fourier period must be the repeat unit or
            # one of its harmonics (unit / m). Edge positions play no part in it.
            m = max(1, round(unit / spectral_period_px))
            mismatch = abs(unit / m - spectral_period_px) / spectral_period_px
            check("spectral_vs_spatial_period", mismatch <= 0.03, round(mismatch, 5), 0.03,
                  "Fourier and edge-derived periods disagree.")

        # Internal standard uncertainty components (relative).
        n_eff = max(1, n)
        u_precision = (sd / sqrt(n_eff) / value_px) if sd is not None else None
        u_definition = (agreement / sqrt(3)) if agreement is not None else None
        u_floor = SUBPIXEL_FLOOR_PX / value_px
        components = {"within_frame_precision": u_precision, "edge_definition": u_definition,
                      "subpixel_floor_assumed": u_floor}
        grid = analysis.get("grid_lock")
        if grid and grid.get("u_edge_pair_px") is not None:
            # Edges rendered on the pixel grid: a width/gap is a difference of
            # two quantised edges; a same-type pitch spreads it over the units.
            u_pair = grid["u_edge_pair_px"]
            if quantity == "unit_period":
                units = max(1.0, analysis["n_bands"] / max(1, k or 1) - 1)
                u_q = u_pair / units
            elif quantity == "adjacent_spacing":
                u_q = u_pair / sqrt(2)
            else:
                u_q = u_pair
            components["pixel_grid_quantisation"] = u_q / value_px
        repeat = None
        if frames:
            vals = [f["value_px"] for f in frames if f.get("value_px")]
            if len(vals) >= 2:
                repeat = float(np.std(vals, ddof=1) / np.mean(vals))
                components["between_frame_repeatability"] = repeat / sqrt(len(vals))
        u_c = sqrt(sum(c * c for c in components.values() if c is not None))
        expanded = 2 * u_c
        check("expanded_internal_uncertainty_rel", expanded <= tol, round(expanded, 5), tol,
              "Internal expanded uncertainty exceeds the tolerance.", "reacquire")
    else:
        precision = band_cv = repeat = None
        components, u_c, expanded = {}, None, None

    offsets = [abs(v) for v in alternatives.values() if v is not None] if value_px is not None else []
    def_sys = (max(offsets) / sqrt(3)) if offsets else None
    status = "accepted" if not reasons and value_px is not None else "rejected"
    to_m = lambda v: None if v is None else float(v) * pixel_m  # noqa: E731
    summary = methods.get(primary_name) or {}
    return {
        "quantity": quantity,
        "selector": selector,
        "status": status,
        "value_m": to_m(value_px) if status == "accepted" else None,
        "candidate_value_m": to_m(value_px),
        "value_px": value_px,
        "unit": "m",
        "pixel_size_m": pixel_m,
        "primary_method": primary_name,
        "method_values_m": {m: to_m(v) for m, v in method_values.items()},
        "populations_m": {
            "width": [to_m(p["median_px"]) for p in summary.get("width_populations", [])],
            "gap": [to_m(p["median_px"]) for p in summary.get("gap_populations", [])],
        },
        "definitions_m": {
            "width_all": to_m(summary.get("width_px")),
            "gap_all": to_m(summary.get("gap_px")),
            "adjacent_spacing": to_m(summary.get("adjacent_spacing_px")),
            "unit_period": to_m(summary.get("unit_period_px")),
            "bands_per_unit": k,
        },
        "precision_rel": precision,
        "repeatability_rel": repeat,
        "resolution": {"pixel_m": pixel_m,
                       "edge_10_90_m": to_m(e1090) if e1090 is not None else None,
                       "min_feature_px": min_feature},
        "method_agreement_rel": agreement,
        "edge_model": analysis.get("edge_model"),
        "gate_methods": gate,
        "alternative_definition_offsets_rel": alternatives,
        "rejected_definitions": {n: dict(info, offset_rel=(rejected_offsets.get(n) if value_px is not None else None))
                                 for n, info in (analysis.get("rejected_definitions") or {}).items()},
        "grid_lock": analysis.get("grid_lock"),
        "uncertainty": {
            "components_rel": components,
            "combined_standard_rel": u_c,
            "expanded_k2_rel": expanded,
            "expanded_k2_m": None if expanded is None or value_px is None else expanded * value_px * pixel_m,
            "scope": ("internal only; excludes instrument scale calibration (not independently "
                      "verified) and the choice of edge definition on rim-dominated SE profiles "
                      "(see alternative_definition_offsets_rel)"),
            # Edge-definition systematic, reported separately and never folded
            # into acceptance: the largest offset to an alternative definition,
            # as a rectangular distribution. Centre-to-centre quantities are
            # largely immune (a symmetric edge offset cancels).
            "definition_systematic_rel": def_sys,
            "expanded_k2_with_definition_rel": (None if expanded is None or def_sys is None
                                                else 2 * sqrt(u_c ** 2 + def_sys ** 2)),
            "definition_limited": bool(def_sys is not None and 2 * def_sys > tol),
        },
        "comb": None if comb is None else {kk: comb.get(kk) for kk in (
            "band_labels", "labels_consistent", "same_type_pitch_px", "sampled_along_px",
            "comb_normal_px", "merged_pairs")},
        "pitch_cross_check": analysis.get("pitch_cross_check"),
        "accuracy_validated": False,
        "checks": checks,
        "reasons": reasons,
        "suggested_actions": sorted(set(suggestions)),
    }

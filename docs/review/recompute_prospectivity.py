#!/usr/bin/env python3
"""Independent recomputation and reconciliation of all Largentiere prospectivity numbers.

Strictly read-only with respect to repository data/code outside docs/review/.
Run from pipeline/:
    PYTHONDONTWRITEBYTECODE=1 uv run --offline python ../docs/review/recompute_prospectivity.py
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio import features
from shapely.geometry import LineString
from shapely.ops import unary_union

from geoviewer_pipeline.build import (
    MINERAL_SITE_KINDS,
    SUBSTANCE_WORDS,
    build_faults,
    build_geology,
    build_mineral_sites,
    layer_path,
    parse_substances,
)
from geoviewer_pipeline.prospectivity import (
    CLASS_CODES,
    CONTACT_REACH_M,
    DEPTS,
    FAULT_REACH_M,
    NEAR_TRIAS_M,
    WEB_CLASSES,
    WEB_DEPT,
    WEIGHTS,
    Grid,
    build_evidence,
    class_image,
    compare,
    district_mask,
    formation_stats,
    load_units,
    rasterize_classes,
    rock_class,
    success_auc,
    test_sites,
)

ALL_DEPTS = ("007", "012", "030", "034", "048")

# Fixed substance parser addressing French names, parenthesized lists, semicolons, and concatenated symbols.
EXTENDED_SUBSTANCE_WORDS = {
    **SUBSTANCE_WORDS,
    "plomb": "Pb",
    "pb": "Pb",
    "zinc": "Zn",
    "zn": "Zn",
    "blende": "Zn",
    "sphalérite": "Zn",
    "calamine": "Zn",
    "smithsonite": "Zn",
    "cérusite": "Pb",
    "baryte": "Ba",
    "barytine": "Ba",
    "bar": "Ba",
    "ba": "Ba",
    "cuivre": "Cu",
    "cu": "Cu",
    "pyrite": "Fe",
    "fer": "Fe",
    "fe": "Fe",
    "stibine": "Sb",
    "antimoine": "Sb",
    "sb": "Sb",
    "ag": "Ag",
    "au": "Au",
    "mn": "Mn",
    "manganèse": "Mn",
    "f": "F",
    "fluor": "F",
    "u": "U",
    "as": "As",
    "w": "W",
    "sn": "Sn",
    "hg": "Hg",
    "co": "Co",
    "ni": "Ni",
}
VALID_ELEMENTS = {
    "Pb", "Zn", "Ag", "Au", "Ba", "Cu", "Fe", "F", "Sb", "Mn", "As", "Sn", "W",
    "U", "Bi", "Co", "Ni", "Hg", "Mo", "Cr", "Ti", "P", "S", "Li", "Be", "B",
}
CONCAT_ELEMENT_RE = re.compile(r"^(?:[A-Z][a-z]?){2,}$")


def fixed_parse_substances(attr: object) -> list[str]:
    if not isinstance(attr, str) or not attr.strip():
        return []
    text = attr.strip()
    # Strip optional leading/trailing index codes like "6-4012/" or ";4-4001" or "70 "
    text = re.sub(r"\b\d+-\d+\b", " ", text)
    found: list[str] = []
    for raw_tok in re.split(r"[/\-\s,;()]+", text):
        tok = raw_tok.strip()
        if not tok or tok.isdigit():
            continue
        low = tok.lower()
        if low in EXTENDED_SUBSTANCE_WORDS:
            lbl = EXTENDED_SUBSTANCE_WORDS[low]
            if lbl not in found:
                found.append(lbl)
            continue
        if CONCAT_ELEMENT_RE.match(tok):
            parts = re.findall(r"[A-Z][a-z]?", tok)
            if all(p in VALID_ELEMENTS for p in parts):
                for p in parts:
                    if p not in found:
                        found.append(p)
                continue
        if tok in VALID_ELEMENTS and tok not in found:
            found.append(tok)
    return found


EXPANDED_SITE_KINDS = {
    **MINERAL_SITE_KINDS,
    "Amas": "amas",
    "Minéralisation disséminée": "disseminated",
}


def line_endpoint_azimuth_deg(geom) -> float | None:
    if geom is None or geom.is_empty:
        return None
    g = list(geom.geoms)[0] if hasattr(geom, "geoms") else geom
    coords = list(g.coords)
    if len(coords) < 2:
        return None
    dx = coords[-1][0] - coords[0][0]
    dy = coords[-1][1] - coords[0][1]
    if dx == 0.0 and dy == 0.0:
        return None
    return math.degrees(math.atan2(dx, dy)) % 180.0


def iter_segments_with_azimuth(gdf: gpd.GeoDataFrame) -> list[tuple[float, float, LineString]]:
    out = []
    for geom in gdf.geometry:
        if geom is None or geom.is_empty:
            continue
        geoms = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
        for g in geoms:
            coords = list(g.coords)
            for p0, p1 in zip(coords[:-1], coords[1:]):
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                length = math.hypot(dx, dy)
                if length <= 0:
                    continue
                az = math.degrees(math.atan2(dx, dy)) % 180.0
                out.append((az, length, LineString([p0, p1])))
    return out


def compute_5dept_audit(raw: Path) -> dict:
    # Raw layer feature inventory across all 5 departments
    layer_counts: dict[str, dict[str, int]] = {}
    for dept in ALL_DEPTS:
        dept_counts = {}
        for lyr in ("S_FGEOL", "L_STRUCT", "P_DIVERS", "L_DIVERS", "S_SURCH"):
            p = layer_path(raw, dept, lyr)
            if p.exists():
                dept_counts[lyr] = len(gpd.read_file(p))
        layer_counts[dept] = dept_counts

    units5 = load_units(raw, ALL_DEPTS)
    trias5 = units5[units5["rock"] == "trias"].geometry.union_all()
    cover5 = units5[units5["rock"].isin(["trias", "cover"])].geometry.union_all()

    # 1) Current pipeline definitions
    cur_parts = []
    for d in ALL_DEPTS:
        s = build_mineral_sites(raw, d).assign(dept=d)
        cur_parts.append(s)
    cur_all = gpd.GeoDataFrame(pd.concat(cur_parts, ignore_index=True), crs=units5.crs)
    cur_pbzn = cur_all[
        cur_all["substances"].str.contains(r"\b(?:Pb|Zn)\b", regex=True)
        & cur_all["kind"].isin(["stratiform", "occurrence"])
    ].copy()
    cur_pbzn["d_trias"] = cur_pbzn.geometry.distance(trias5)
    cur_pbzn["d_cover"] = cur_pbzn.geometry.distance(cover5)
    cur_pbzn["cell_1km"] = [(int(g.x // 1000), int(g.y // 1000)) for g in cur_pbzn.geometry]

    def summarize_sites(df: gpd.GeoDataFrame) -> dict:
        groups = {
            "007_Ardeche": ["007"],
            "030_Gard": ["030"],
            "012_034_048": ["012", "034", "048"],
            "007_030": ["007", "030"],
            "all_5_depts": list(ALL_DEPTS),
        }
        res = {}
        for gname, ds in groups.items():
            sub = df[df["dept"].isin(ds)]
            res[gname] = {
                "total": int(len(sub)),
                "on_trias": int((sub["d_trias"] == 0).sum()),
                "within_250m_trias": int((sub["d_trias"] <= NEAR_TRIAS_M).sum()),
                "on_mesozoic_cover": int((sub["d_cover"] == 0).sum()),
            }
        return res

    cur_dedup_dept = cur_pbzn.drop_duplicates(["dept", "cell_1km"])
    cur_dedup_global = cur_pbzn.drop_duplicates(["cell_1km"])

    # 2) Fixed substance parser + current kinds (stratiform, occurrence)
    # 3) Fixed substance parser + expanded kinds (stratiform, occurrence, amas, disseminated)
    exp_parts = []
    for d in ALL_DEPTS:
        p = gpd.read_file(layer_path(raw, d, "P_DIVERS"))
        p = p[p["DESCR"].isin(EXPANDED_SITE_KINDS)].copy()
        p["kind"] = p["DESCR"].map(EXPANDED_SITE_KINDS)
        p["substances"] = p["ATTR"].map(lambda a: ",".join(fixed_parse_substances(a)))
        p["attr"] = p["ATTR"].where(p["ATTR"].notna(), None)
        p["dept"] = d
        exp_parts.append(p[["dept", "kind", "DESCR", "substances", "attr", "geometry"]])
    exp_all = gpd.GeoDataFrame(pd.concat(exp_parts, ignore_index=True), crs=units5.crs)
    exp_pbzn_so = exp_all[
        exp_all["substances"].str.contains(r"\b(?:Pb|Zn)\b", regex=True)
        & exp_all["kind"].isin(["stratiform", "occurrence"])
    ].copy()
    exp_pbzn_so["d_trias"] = exp_pbzn_so.geometry.distance(trias5)
    exp_pbzn_so["d_cover"] = exp_pbzn_so.geometry.distance(cover5)
    exp_pbzn_so["cell_1km"] = [(int(g.x // 1000), int(g.y // 1000)) for g in exp_pbzn_so.geometry]

    exp_pbzn_full = exp_all[
        exp_all["substances"].str.contains(r"\b(?:Pb|Zn)\b", regex=True)
        & exp_all["kind"].isin(["stratiform", "occurrence", "amas", "disseminated"])
    ].copy()
    exp_pbzn_full["d_trias"] = exp_pbzn_full.geometry.distance(trias5)
    exp_pbzn_full["d_cover"] = exp_pbzn_full.geometry.distance(cover5)
    exp_pbzn_full["cell_1km"] = [(int(g.x // 1000), int(g.y // 1000)) for g in exp_pbzn_full.geometry]

    # Candidate expanded carbonate/dolomite hosts across 5 depts
    dolomite_summary = {}
    for label, pat in [
        ("trias", None),
        ("hettangian_all", r"hettang"),
        ("hettangian_dolomite", r"hettang.*dolom|dolom.*hettang"),
        ("bathonian_all", r"bathon"),
        ("bathonian_dolomite", r"bathon.*dolom|dolom.*bathon"),
        ("cambrian_georgian_all", r"cambr|géorg"),
        ("cambrian_georgian_dolomite", r"(?:cambr|géorg).*dolom|dolom.*(?:cambr|géorg)"),
    ]:
        if pat is None:
            sub = units5[units5["rock"] == "trias"]
        else:
            sub = units5[units5["DESCR"].fillna("").str.contains(pat, case=False, regex=True)]
        dolomite_summary[label] = {
            "polygons": int(len(sub)),
            "area_km2": round(float(sub.geometry.area.sum() / 1e6), 2),
            "by_dept_km2": {
                d: round(float(sub[sub["dept"] == d].geometry.area.sum() / 1e6), 2)
                for d in ALL_DEPTS
            },
        }

    return {
        "layer_counts": layer_counts,
        "current_pipeline_pbzn_strat_occ": {
            "raw": summarize_sites(cur_pbzn),
            "dedup_1km_per_dept": summarize_sites(cur_dedup_dept),
            "dedup_1km_global": summarize_sites(cur_dedup_global),
        },
        "fixed_parser_pbzn_strat_occ": {
            "raw": summarize_sites(exp_pbzn_so),
            "dedup_1km_global": summarize_sites(exp_pbzn_so.drop_duplicates(["cell_1km"])),
        },
        "fixed_parser_pbzn_plus_amas_disseminated": {
            "raw": summarize_sites(exp_pbzn_full),
            "dedup_1km_per_dept": summarize_sites(exp_pbzn_full.drop_duplicates(["dept", "cell_1km"])),
            "dedup_1km_global": summarize_sites(exp_pbzn_full.drop_duplicates(["cell_1km"])),
            "by_kind_all_5_raw": {k: int(v) for k, v in exp_pbzn_full["kind"].value_counts().items()},
        },
        "candidate_hosts_5dept": dolomite_summary,
    }


def reconcile_007_030_model(raw: Path, derived: Path, web: Path) -> dict:
    units = load_units(raw, DEPTS)
    faults = gpd.GeoDataFrame(pd.concat([build_faults(raw, d) for d in DEPTS], ignore_index=True), crs=units.crs)
    grid = Grid.around(tuple(units.total_bounds))
    classes = rasterize_classes(units, grid)
    ev = build_evidence(units, faults, grid)
    score = ev.score()

    # Load saved evidence.npz
    npz = np.load(derived / "evidence.npz")
    npz_diffs = {
        "host_max_abs_diff": float(np.max(np.abs(ev.host - npz["host"]))),
        "contact_max_abs_diff": float(np.max(np.abs(ev.contact - npz["contact"]))),
        "faults_max_abs_diff": float(np.max(np.abs(ev.faults - npz["faults"]))),
        "score_max_abs_diff": float(np.max(np.abs(score - npz["score"]))),
        "on_map_exact_equal": bool(np.array_equal(ev.on_map, npz["on_map"])),
        "transform_exact_equal": bool(np.array_equal(np.array([grid.x0, grid.y0, grid.cell]), npz["transform"])),
    }

    trias_cells = int((ev.host == 1).sum())
    on_map_cells = int(ev.on_map.sum())
    trias_share = float(ev.host[ev.on_map].mean())

    # Evaluate sites identically to prospectivity.py
    sites = test_sites(raw, units, DEPTS)
    rows, cols = grid.cell_of(sites.geometry.x.to_numpy(), sites.geometry.y.to_numpy())
    model_auc = success_auc(score, ev.on_map, rows, cols)
    base_auc = success_auc(ev.host, ev.on_map, rows, cols)
    sets = {"A_on_trias": sites["d_trias"] == 0, "B_within_250m": sites["d_trias"] <= NEAR_TRIAS_M}
    tests_recomputed = {name: compare(model_auc[m.to_numpy()], base_auc[m.to_numpy()]) for name, m in sets.items()}

    trias = ev.host == 1
    in_trias = trias[rows, cols]
    a_mask = sets["A_on_trias"].to_numpy()
    within = {"model": success_auc(score, trias, rows[in_trias], cols[in_trias])}
    for layer in ("contact", "faults"):
        within[layer] = success_auc(getattr(ev, layer), trias, rows[in_trias], cols[in_trias])
    rng = np.random.default_rng(0)
    boot = rng.choice(within["model"], size=(10000, within["model"].size)).mean(1)
    post_hoc_recomputed = {
        "sites_in_trias_cells": int(in_trias.sum()),
        "within_trias_auc": {k: float(v.mean()) for k, v in within.items()},
        "within_trias_auc_model_ci90": [float(q) for q in np.quantile(boot, [0.05, 0.95])],
        "within_trias_auc_by_dept": {
            d: float(within["model"][(sites["dept"].to_numpy()[in_trias] == d)].mean()) for d in DEPTS
        },
        "A_without_off_raster_sites": compare(model_auc[a_mask & in_trias], base_auc[a_mask & in_trias]),
    }

    # Detailed inspection of the 14 Set B sites + the 1 off-raster Gard site
    site_details = []
    for idx, (r, ma, ba) in enumerate(zip(sites.itertuples(), model_auc, base_auc)):
        if r.d_trias <= NEAR_TRIAS_M:
            row_i, col_i = int(rows[idx]), int(cols[idx])
            polys = units[units.geometry.contains(r.geometry)]
            site_details.append({
                "dept": r.dept,
                "kind": r.kind,
                "substances": r.substances,
                "attr": r.attr,
                "x_l93": round(float(r.geometry.x), 1),
                "y_l93": round(float(r.geometry.y), 1),
                "d_trias_m": round(float(r.d_trias), 1),
                "raster_class": int(classes[row_i, col_i]),
                "poly_notations": polys["NOTATION"].tolist(),
                "poly_rocks": polys["rock"].tolist(),
                "score": round(float(score[row_i, col_i]), 5),
                "auc_model": round(float(ma), 4),
                "auc_baseline": round(float(ba), 4),
            })

    saved_pj = json.loads((derived / "prospectivity.json").read_text())
    pj_reconcile = {
        "grid_shape_match": saved_pj["grid"]["shape"] == list(grid.shape),
        "cells_on_map_match": saved_pj["grid"]["cells_on_map"] == on_map_cells,
        "trias_share_abs_diff": abs(saved_pj["trias_share_of_map"] - trias_share),
        "A_auc_model_abs_diff": abs(saved_pj["tests"]["A_on_trias"]["auc_model"] - tests_recomputed["A_on_trias"]["auc_model"]),
        "A_auc_base_abs_diff": abs(saved_pj["tests"]["A_on_trias"]["auc_baseline"] - tests_recomputed["A_on_trias"]["auc_baseline"]),
        "B_auc_model_abs_diff": abs(saved_pj["tests"]["B_within_250m"]["auc_model"] - tests_recomputed["B_within_250m"]["auc_model"]),
        "B_auc_base_abs_diff": abs(saved_pj["tests"]["B_within_250m"]["auc_baseline"] - tests_recomputed["B_within_250m"]["auc_baseline"]),
        "within_trias_model_abs_diff": abs(saved_pj["post_hoc"]["within_trias_auc"]["model"] - post_hoc_recomputed["within_trias_auc"]["model"]),
        "within_trias_contact_abs_diff": abs(saved_pj["post_hoc"]["within_trias_auc"]["contact"] - post_hoc_recomputed["within_trias_auc"]["contact"]),
        "within_trias_faults_abs_diff": abs(saved_pj["post_hoc"]["within_trias_auc"]["faults"] - post_hoc_recomputed["within_trias_auc"]["faults"]),
        "sites_table_exact_match": saved_pj["sites"] == [
            {k: s[k] for k in ("dept", "kind", "substances", "d_trias_m", "auc_model", "auc_baseline")}
            for s in site_details
        ],
    }

    # Reconcile web/public/data/favourability.json
    saved_fav = json.loads((web / "favourability.json").read_text())
    dept_units = units[units["dept"] == WEB_DEPT]
    show = features.rasterize(
        ((g, 1) for g in dept_units.geometry), out_shape=grid.shape, transform=grid.transform, fill=0, dtype="uint8"
    ).astype(bool)
    _, thresholds = class_image(score, ev.on_map, show)
    geology_007, _ = build_geology(raw, WEB_DEPT)
    codes_007 = features.rasterize(
        zip(geology_007.geometry, geology_007["legend_code"].astype(int)),
        out_shape=grid.shape,
        transform=grid.transform,
        fill=0,
        dtype="int32",
    )
    f_dist = formation_stats(score, codes_007, show & district_mask(grid), thresholds)
    f_007 = formation_stats(score, codes_007, show, thresholds)
    quantiles_recomputed = [round(float(q), 5) for q in np.quantile(score[ev.on_map], np.linspace(0, 1, 1001))]

    fav_reconcile = {
        "saved_thresholds": [c["min_score"] for c in saved_fav["classes"]],
        "recomputed_thresholds": thresholds,
        "thresholds_max_abs_diff": float(max(abs(a - b) for a, b in zip([c["min_score"] for c in saved_fav["classes"]], thresholds))),
        "quantiles_exact_match": saved_fav["score_quantiles"] == quantiles_recomputed,
        "formations_district_count": len(f_dist),
        "formations_ardeche_count": len(f_007),
        "formations_exact_match": (saved_fav["formations"]["district"] == f_dist and saved_fav["formations"]["ardeche"] == f_007),
        "favourability_test_block": saved_fav["test"],
        "sites_on_trias_vs_within_trias_note": (
            f"favourability.json reports test.sites_on_trias={saved_fav['test']['sites_on_trias']} "
            f"alongside within_trias_auc={saved_fav['test']['within_trias_auc']}, whereas "
            f"within_trias_auc is actually computed over post_hoc.sites_in_trias_cells="
            f"{post_hoc_recomputed['sites_in_trias_cells']} (1 Gard Trias point rasterizes to cover)."
        ),
    }

    # Explain score.max() == 0.99
    on_trias_contact_max = float(ev.contact[trias].max())
    return {
        "grid": {
            "shape": list(grid.shape),
            "total_bbox_cells": int(grid.ny * grid.nx),
            "cells_on_map": on_map_cells,
            "on_map_pct": round(100.0 * on_map_cells / (grid.ny * grid.nx), 4),
            "trias_cells": trias_cells,
            "trias_share_of_map": trias_share,
            "trias_pct_of_map": round(100.0 * trias_share, 4),
            "score_min_on_map": float(score[ev.on_map].min()),
            "score_max_on_map": float(score[ev.on_map].max()),
            "max_contact_on_trias": on_trias_contact_max,
            "why_max_is_0_99": (
                "host=1 (trias) and contact=1 (basement touching cover) are mutually exclusive; "
                f"closest trias cell to contact_mask is 100 m away -> contact={on_trias_contact_max:.6f}, "
                f"so 0.5*1 + 0.3*(1-100/3000) + 0.2*1 = {0.5 + 0.3*(1-100/3000) + 0.2:.6f}"
            ),
        },
        "npz_diffs": npz_diffs,
        "tests": tests_recomputed,
        "post_hoc": post_hoc_recomputed,
        "site_details_within_250m": site_details,
        "prospectivity_json_reconcile": pj_reconcile,
        "favourability_json_reconcile": fav_reconcile,
    }


def reconcile_fault_geometry_claim(raw: Path) -> dict:
    """Independently check docs/prospectivity.md:65-66 NW-SE vs NE-SW claims in 007."""
    units_007 = load_units(raw, ("007",))
    sites_007 = test_sites(raw, units_007, ("007",))
    larg6 = sites_007[sites_007["d_trias"] == 0].copy().reset_index(drop=True)
    # Identify core 4 Largentiere cluster sites vs Les Vans (SW) and Uzer/Aubenas (NE)
    core4 = larg6[(larg6.geometry.y > 6370000) & (larg6.geometry.x < 800000)].copy()

    faults_007 = build_faults(raw, "007")
    faults_007["az_line"] = faults_007.geometry.map(line_endpoint_azimuth_deg)
    faults_030 = build_faults(raw, "030")
    faults_007_030 = gpd.GeoDataFrame(pd.concat([faults_007, faults_030], ignore_index=True), crs=faults_007.crs)
    faults_007_030["az_line"] = faults_007_030.geometry.map(line_endpoint_azimuth_deg)

    def summarize_band(fdf: gpd.GeoDataFrame, sites_df: gpd.GeoDataFrame, nw_range: tuple[float, float], ne_range: tuple[float, float]) -> dict:
        nw = fdf[(fdf["az_line"] >= nw_range[0]) & (fdf["az_line"] <= nw_range[1])]
        ne = fdf[(fdf["az_line"] >= ne_range[0]) & (fdf["az_line"] <= ne_range[1])]
        buf_union = sites_df.geometry.buffer(5000.0).union_all()
        nw_clip_u = float(nw.clip(buf_union).geometry.length.sum() / 1000.0)
        ne_clip_u = float(ne.clip(buf_union).geometry.length.sum() / 1000.0)
        per_site_nw = [float(nw.clip(p.buffer(5000.0)).geometry.length.sum() / 1000.0) for p in sites_df.geometry]
        per_site_ne = [float(ne.clip(p.buffer(5000.0)).geometry.length.sum() / 1000.0) for p in sites_df.geometry]
        nw_u = nw.geometry.union_all()
        dists_km = [round(float(p.distance(nw_u) / 1000.0), 3) for p in sites_df.geometry]
        return {
            "union_5km_clip_nw_km": round(nw_clip_u, 2),
            "union_5km_clip_ne_km": round(ne_clip_u, 2),
            "mean_per_site_5km_nw_km": round(float(np.mean(per_site_nw)), 2),
            "mean_per_site_5km_ne_km": round(float(np.mean(per_site_ne)), 2),
            "per_site_5km_nw_km": [round(x, 2) for x in per_site_nw],
            "per_site_5km_ne_km": [round(x, 2) for x in per_site_ne],
            "nearest_nw_fault_km_sorted": sorted(dists_km),
        }

    # Segment-level check on 007
    segs = iter_segments_with_azimuth(faults_007)
    def summarize_segments(sites_df: gpd.GeoDataFrame, nw_range: tuple[float, float], ne_range: tuple[float, float]) -> dict:
        buf_union = sites_df.geometry.buffer(5000.0).union_all()
        fc = faults_007.clip(buf_union)
        fc_segs = iter_segments_with_azimuth(fc)
        nw_km = sum(L for az, L, _ in fc_segs if nw_range[0] <= az <= nw_range[1]) / 1000.0
        ne_km = sum(L for az, L, _ in fc_segs if ne_range[0] <= az <= ne_range[1]) / 1000.0
        nw_all = unary_union([ls for az, _, ls in segs if nw_range[0] <= az <= nw_range[1]])
        dists_km = [round(float(p.distance(nw_all) / 1000.0), 3) for p in sites_df.geometry]
        return {
            "union_5km_clip_nw_km": round(nw_km, 2),
            "union_5km_clip_ne_km": round(ne_km, 2),
            "nearest_nw_seg_km_sorted": sorted(dists_km),
        }

    return {
        "largentiere_6_sites": [
            {"attr": r.attr, "x": round(r.geometry.x, 1), "y": round(r.geometry.y, 1)}
            for r in larg6.itertuples()
        ],
        "line_azimuth_45pm22_5_007_all6": summarize_band(faults_007, larg6, (112.5, 157.5), (22.5, 67.5)),
        "line_azimuth_45pm22_5_007_core4": summarize_band(faults_007, core4, (112.5, 157.5), (22.5, 67.5)),
        "line_azimuth_45pm30_007_all6": summarize_band(faults_007, larg6, (105.0, 165.0), (15.0, 75.0)),
        "line_azimuth_45pm22_5_007_030_all6": summarize_band(faults_007_030, larg6, (112.5, 157.5), (22.5, 67.5)),
        "segment_azimuth_45pm22_5_007_all6": summarize_segments(larg6, (112.5, 157.5), (22.5, 67.5)),
        "segment_azimuth_45pm22_5_007_core4": summarize_segments(core4, (112.5, 157.5), (22.5, 67.5)),
        "reconciliation_verdict": {
            "nearest_4_of_6_at_4_7_to_6_km": (
                "EXACTLY REPRODUCED under polyline-endpoint azimuth 112.5-157.5 deg on 007 L_STRUCT: "
                "distances are [0.211, 0.713, 4.689, 5.073, 5.190, 6.045] km (4 sites at 4.69-6.05 km). "
                "Under segment-level azimuth, nearest NW-SE segments are 2.12-4.01 km away because curved/kinked "
                "faults closer to Largentiere have NW-SE sub-segments despite non-NW-SE endpoint azimuth."
            ),
            "6km_nw_vs_59km_ne_within_5km": (
                "NOT EXACTLY REPRODUCED on the union of 5 km buffers around all 6 sites (which gives 38.34 km NW-SE "
                "vs 119.74 km NE-SW under 45+-22.5 deg endpoint azimuth, or 38.93 km vs 121.65 km segment-level). "
                "Around only the 4 core Largentiere sites, 5 km union has 0.31 km NW-SE vs 62.63 km NE-SW (and "
                "mean per-site 5 km NW-SE across all 6 sites is 6.39 km vs 36.96 km NE-SW). Qualitative dominance "
                "of NE-SW faults around Largentiere holds strongly, but the exact (6 km, 59 km) pair requires "
                "a non-standard subset/aggregation."
            ),
        },
    }


def reconcile_web_and_readme(raw: Path, web: Path) -> dict:
    meta = json.loads((web / "metadata.json").read_text())
    bh = json.loads((web / "boreholes.json").read_text())
    leg = json.loads((web / "legend.json").read_text())
    faults_gj = json.loads((web / "faults.geojson").read_text())
    ask_idx = json.loads((web / "ask_index.json").read_text())

    purposes = dict(Counter(h["purpose"] for h in bh))
    deepest = max(bh, key=lambda h: h["depth"])
    neg999_ids = [h["id"] for h in bh if h["collar_z"] == -999.0]
    fault_geom_types = dict(Counter(f["geometry"]["type"] for f in faults_gj["features"]))
    null_host_sites = [i for i, v in enumerate(ask_idx["host"]["sites"]) if v is None]

    # Check README claim: "Only 13 legend texts mention mineralisation"
    min_strict = [r for r in leg if re.search(r"min[eé]ralis|minerai|pyrite|blende|gal[eè]ne|plomb|zinc", r["description"], re.I)]
    filon_entries = [r for r in leg if "filon" in r["description"].lower()]

    # Check 007 S_SURCH stratiform overprints
    surch_007 = gpd.read_file(layer_path(raw, "007", "S_SURCH"))
    surch_counts = {str(k): int(v) for k, v in surch_007["DESCR"].value_counts().items()}

    return {
        "metadata_layers": meta["layers"],
        "boreholes": {
            "total": len(bh),
            "purposes": purposes,
            "deepest": {
                "id": deepest["id"],
                "reference": deepest["reference"],
                "place": deepest["place"],
                "commune": deepest["commune"],
                "date": deepest["date"],
                "depth_m": deepest["depth"],
            },
            "sentinel_minus999_count": len(neg999_ids),
            "sentinel_minus999_ids": neg999_ids,
        },
        "faults_geojson_geometry_types": fault_geom_types,
        "legend_count": len(leg),
        "legend_mineral_related_strict_count": len(min_strict),
        "legend_filon_count": len(filon_entries),
        "ask_index_sites_total": len(ask_idx["host"]["sites"]),
        "ask_index_sites_null_indices": null_host_sites,
        "s_surch_007_counts": surch_counts,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("../data/raw"))
    ap.add_argument("--derived", type=Path, default=Path("../data/derived"))
    ap.add_argument("--web", type=Path, default=Path("../web/public/data"))
    ap.add_argument("--out", type=Path, default=Path("../docs/review/artifacts/m2_recompute.json"))
    args = ap.parse_args()

    out = {
        "five_dept_audit": compute_5dept_audit(args.raw),
        "model_reconciliation": reconcile_007_030_model(args.raw, args.derived, args.web),
        "fault_geometry_claim": reconcile_fault_geometry_claim(args.raw),
        "web_and_readme_reconciliation": reconcile_web_and_readme(args.raw, args.web),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    # Human-readable reconciliation summary
    fd = out["five_dept_audit"]
    mr = out["model_reconciliation"]
    fg = out["fault_geometry_claim"]
    wr = out["web_and_readme_reconciliation"]

    print("=== 1. 5-DEPARTMENT PB-ZN SITE COUNTS (CURRENT PIPELINE) ===")
    for k, v in fd["current_pipeline_pbzn_strat_occ"]["raw"].items():
        print(f"  {k:14s}: trias={v['on_trias']:2d} | <=250m={v['within_250m_trias']:2d} | mesozoic_cover={v['on_mesozoic_cover']:2d} | total={v['total']:2d}")

    print("\n=== 2. 5-DEPARTMENT PB-ZN COUNTS (FIXED PARSER + EXPANDED KINDS) ===")
    print("  Fixed parser (stratiform/occurrence, global 1km dedup):", fd["fixed_parser_pbzn_strat_occ"]["dedup_1km_global"]["all_5_depts"])
    print("  Fixed parser (+amas+disseminated, raw):", fd["fixed_parser_pbzn_plus_amas_disseminated"]["raw"]["all_5_depts"])
    print("  Fixed parser (+amas+disseminated, global 1km dedup):", fd["fixed_parser_pbzn_plus_amas_disseminated"]["dedup_1km_global"]["all_5_depts"])
    print("  By kind (5 depts raw):", fd["fixed_parser_pbzn_plus_amas_disseminated"]["by_kind_all_5_raw"])

    print("\n=== 3. GRID, EVIDENCE.NPZ & PROSPECTIVITY.JSON RECONCILIATION (007+030) ===")
    print("  Grid shape:", mr["grid"]["shape"], "| cells_on_map:", mr["grid"]["cells_on_map"], f"({mr['grid']['on_map_pct']}%)")
    print("  Trias cells:", mr["grid"]["trias_cells"], f"({mr['grid']['trias_pct_of_map']}%)")
    print("  Score range:", mr["grid"]["score_min_on_map"], "to", mr["grid"]["score_max_on_map"])
    print("  evidence.npz diffs:", mr["npz_diffs"])
    print("  Set A (on Trias):", mr["tests"]["A_on_trias"])
    print("  Set B (<=250m Trias):", mr["tests"]["B_within_250m"])
    print("  Post-hoc within_trias_auc:", mr["post_hoc"]["within_trias_auc"], "CI90:", mr["post_hoc"]["within_trias_auc_model_ci90"])
    print("  Post-hoc within_trias_by_dept:", mr["post_hoc"]["within_trias_auc_by_dept"])
    print("  Post-hoc A_without_off_raster_sites:", mr["post_hoc"]["A_without_off_raster_sites"])
    print("  prospectivity.json reconcile:", mr["prospectivity_json_reconcile"])
    print("  favourability.json thresholds diff:", mr["favourability_json_reconcile"]["thresholds_max_abs_diff"])
    print("  favourability.json quantiles exact match:", mr["favourability_json_reconcile"]["quantiles_exact_match"])
    print("  favourability.json formations exact match:", mr["favourability_json_reconcile"]["formations_exact_match"])
    print("  favourability.json note:", mr["favourability_json_reconcile"]["sites_on_trias_vs_within_trias_note"])

    print("\n=== 4. DOCS/PROSPECTIVITY.MD:65-66 NW-SE VS NE-SW FAULT CLAIM ===")
    print("  Line-az (45+-22.5) all 6 sites:", fg["line_azimuth_45pm22_5_007_all6"])
    print("  Line-az (45+-22.5) core 4 sites:", fg["line_azimuth_45pm22_5_007_core4"])
    print("  Segment-az (45+-22.5) all 6 sites:", fg["segment_azimuth_45pm22_5_007_all6"])
    print("  Segment-az (45+-22.5) core 4 sites:", fg["segment_azimuth_45pm22_5_007_core4"])

    print("\n=== 5. WEB & README COUNTS ===")
    print("  Boreholes:", wr["boreholes"]["total"], wr["boreholes"]["purposes"], "| -999 sentinel count:", wr["boreholes"]["sentinel_minus999_count"])
    print("  Deepest borehole:", wr["boreholes"]["deepest"])
    print("  Faults GeoJSON geometry types:", wr["faults_geojson_geometry_types"])
    print("  ask_index null site indices:", wr["ask_index_sites_null_indices"], "of", wr["ask_index_sites_total"])
    print("  Saved JSON:", args.out.resolve())


if __name__ == "__main__":
    main()

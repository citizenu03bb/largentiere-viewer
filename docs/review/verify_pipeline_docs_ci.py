#!/usr/bin/env python3
"""Read-only, offline verification script for pipeline/, docs/, README.md,
web/public/data/, licensing metadata, and .github/workflows/pages.yml.

Run from pipeline/:
    PYTHONDONTWRITEBYTECODE=1 uv run --offline python ../docs/review/verify_pipeline_docs_ci.py
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import gzip
import json
import math
import re
import tomllib
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from shapely.geometry import Point, box

from geoviewer_pipeline.ask_index import DISTRICT, build_ask_index
from geoviewer_pipeline.boreholes import _number, build_boreholes, normalise, purpose
from geoviewer_pipeline.build import (
    MINERAL_SITE_KINDS,
    build_faults,
    build_geology,
    build_mineral_sites,
    cmyk_to_hex,
    fault_kind,
    file_date,
    layer_path,
    parse_substances,
    to_web,
)
from geoviewer_pipeline.prospectivity import (
    CELL_M,
    CONTACT_REACH_M,
    DEPTS,
    FAULT_REACH_M,
    NEAR_TRIAS_M,
    WEIGHTS,
    Grid,
    build_evidence,
    load_units,
    rock_class,
    test_sites,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ALL_DEPTS = ("007", "012", "030", "034", "048")


# ---------------------------------------------------------------------------
# 1. Boreholes verification
# ---------------------------------------------------------------------------
def verify_boreholes(root: Path) -> dict[str, Any]:
    snap_path = root / "data/snapshots/bss_largentiere.geojson"
    built_path = root / "web/public/data/boreholes.json"
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    raw_features = snap["features"]
    built = json.loads(built_path.read_text(encoding="utf-8"))

    rebuilt = build_boreholes(snap_path)
    matches_built = rebuilt == built

    drop_reasons = Counter()
    drop_combos = Counter()
    kept_records: list[dict[str, Any]] = []
    negative_collar_records: list[dict[str, Any]] = []
    dropped_sentinel_zsol: list[dict[str, Any]] = []

    coord_diffs_raw: list[dict[str, Any]] = []
    coord_diffs_kept: list[dict[str, Any]] = []
    missing_geom_count = 0

    for idx, feat in enumerate(raw_features):
        p = feat.get("properties") or {}
        depth = _number(p.get("prof_atteinte"))
        zsol = _number(p.get("zsol"))
        z_bdalti = _number(p.get("z_bdalti"))
        collar = zsol if zsol is not None else z_bdalti
        lon = _number(p.get("longitude"))
        lat = _number(p.get("latitude"))
        conf = p.get("confidentialite")

        reasons: list[str] = []
        if depth is None or depth <= 0:
            reasons.append("no_or_zero_depth")
        if collar is None:
            reasons.append("no_collar_z")
        if lon is None or lat is None:
            reasons.append("no_lon_or_lat")
        if conf not in (None, "", "Public"):
            reasons.append(f"confidential:{conf}")

        geom = feat.get("geometry")
        if geom and geom.get("type") == "Point" and len(geom.get("coordinates", [])) >= 2:
            glon, glat = float(geom["coordinates"][0]), float(geom["coordinates"][1])
            if lon is not None and lat is not None:
                dlon = abs(glon - lon)
                dlat = abs(glat - lat)
                if dlon > 0 or dlat > 0:
                    coord_diffs_raw.append({
                        "index": idx,
                        "id": p.get("bss_id") or p.get("reference"),
                        "prop_lon": lon,
                        "prop_lat": lat,
                        "geom_lon": glon,
                        "geom_lat": glat,
                        "abs_dlon": dlon,
                        "abs_dlat": dlat,
                    })
        else:
            missing_geom_count += 1

        rec = normalise(feat)
        if rec is None:
            for r in reasons:
                drop_reasons[r] += 1
            drop_combos["+".join(reasons)] += 1
            if zsol is not None and zsol <= -999:
                dropped_sentinel_zsol.append({
                    "id": p.get("bss_id") or p.get("reference"),
                    "zsol": p.get("zsol"),
                    "z_bdalti": p.get("z_bdalti"),
                    "prof_atteinte": p.get("prof_atteinte"),
                    "reasons": reasons,
                })
        else:
            kept_records.append(rec)
            if geom and geom.get("type") == "Point" and len(geom.get("coordinates", [])) >= 2:
                glon, glat = float(geom["coordinates"][0]), float(geom["coordinates"][1])
                dlon = abs(glon - lon)
                dlat = abs(glat - lat)
                if dlon > 1e-6 or dlat > 1e-6:
                    coord_diffs_kept.append({
                        "id": rec["id"],
                        "abs_dlon": dlon,
                        "abs_dlat": dlat,
                    })
            if rec["collar_z"] < 0 or (zsol is not None and zsol <= -999):
                negative_collar_records.append({
                    "id": rec["id"],
                    "reference": rec["reference"],
                    "purpose": rec["purpose"],
                    "depth": rec["depth"],
                    "collar_z": rec["collar_z"],
                    "collar_z_source": rec["collar_z_source"],
                    "raw_zsol": p.get("zsol"),
                    "raw_z_bdalti": p.get("z_bdalti"),
                    "lon": rec["lon"],
                    "lat": rec["lat"],
                    "commune": rec["commune"],
                })

    collar_sources = Counter(r["collar_z_source"] for r in built)
    purposes = Counter(r["purpose"] for r in built)
    has_log_counts = Counter(r["has_log"] for r in built)
    inclined_holes = [
        {"id": r["id"], "reference": r["reference"], "nature": r["nature"], "depth": r["depth"], "purpose": r["purpose"]}
        for r in built
        if r["inclined"]
    ]
    natures = Counter(r["nature"] for r in built)
    deepest = max(built, key=lambda r: r["depth"])

    max_dlon_raw = max((d["abs_dlon"] for d in coord_diffs_raw), default=0.0)
    max_dlat_raw = max((d["abs_dlat"] for d in coord_diffs_raw), default=0.0)
    gt_1e6_raw = [d for d in coord_diffs_raw if d["abs_dlon"] > 1e-6 or d["abs_dlat"] > 1e-6]

    return {
        "snapshot_retrieved": snap.get("retrieved"),
        "raw_count": len(raw_features),
        "kept_count": len(built),
        "dropped_count": len(raw_features) - len(built),
        "rebuilt_matches_built": matches_built,
        "drop_reasons_marginal": dict(sorted(drop_reasons.items())),
        "drop_reasons_exclusive": dict(sorted(drop_combos.items())),
        "collar_z_sources": dict(sorted(collar_sources.items())),
        "negative_or_sentinel_collar_kept": negative_collar_records,
        "negative_or_sentinel_collar_dropped": dropped_sentinel_zsol,
        "purposes": dict(sorted(purposes.items())),
        "has_log_counts": {str(k): v for k, v in sorted(has_log_counts.items())},
        "inclined_holes": inclined_holes,
        "natures": dict(sorted(natures.items())),
        "deepest_borehole": {
            "id": deepest["id"],
            "reference": deepest["reference"],
            "depth": deepest["depth"],
            "collar_z": deepest["collar_z"],
            "date": deepest["date"],
            "purpose": deepest["purpose"],
            "commune": deepest["commune"],
        },
        "props_vs_geometry_coords": {
            "missing_geom_count": missing_geom_count,
            "raw_nonzero_diff_count": len(coord_diffs_raw),
            "raw_gt_1e6_deg_count": len(gt_1e6_raw),
            "kept_gt_1e6_deg_count": len(coord_diffs_kept),
            "raw_max_abs_dlon_deg": max_dlon_raw,
            "raw_max_abs_dlat_deg": max_dlat_raw,
            "raw_gt_1e6_samples": gt_1e6_raw[:10],
        },
    }


# ---------------------------------------------------------------------------
# 2. Build pipeline verification
# ---------------------------------------------------------------------------
def verify_build(root: Path) -> dict[str, Any]:
    raw_dir = root / "data/raw"
    web_dir = root / "web/public/data"

    # 2a. faults.geojson Point collapse
    faults_json = json.loads((web_dir / "faults.geojson").read_text(encoding="utf-8"))
    fault_features = faults_json["features"]
    geom_type_counts = Counter(f["geometry"]["type"] for f in fault_features)

    # Also build faults in EPSG:2154 to inspect original Lambert-93 lengths of Point-collapsed features
    l_struct_007 = gpd.read_file(layer_path(raw_dir, "007", "L_STRUCT"))
    dropped_l_struct_007 = Counter(l_struct_007[l_struct_007["DESCR"].map(fault_kind).isna()]["DESCR"])
    faults_2154 = build_faults(raw_dir, "007").reset_index(drop=True)
    faults_web_df = to_web(faults_2154, 10.0).reset_index(drop=True)

    point_faults: list[dict[str, Any]] = []
    for idx, feat in enumerate(fault_features):
        if feat["geometry"]["type"] == "Point":
            orig_row = faults_2154.iloc[idx]
            web_row = faults_web_df.iloc[idx]
            coords_rounded = feat["geometry"]["coordinates"]
            # Check rounded endpoints from unrounded WGS84 LineString
            wgs_coords = list(web_row.geometry.coords)
            point_faults.append({
                "index": idx,
                "kind": feat["properties"]["kind"],
                "certainty": feat["properties"]["certainty"],
                "description": feat["properties"]["description"],
                "geojson_coords": coords_rounded,
                "l93_length_m": round(float(orig_row.geometry.length), 3),
                "wgs84_vertex_count": len(wgs_coords),
                "wgs84_first_vertex": [round(v, 8) for v in wgs_coords[0]],
                "wgs84_last_vertex": [round(v, 8) for v in wgs_coords[-1]],
            })

    # 2b. MINERAL_SITE_KINDS excluding Amas, and parse_substances defects across 5 depts
    p_divers_summary: dict[str, Any] = {}
    amas_details: dict[str, list[dict[str, Any]]] = {}
    missed_pb_zn_007_030: list[dict[str, Any]] = []
    missed_pb_zn_all_depts: list[dict[str, Any]] = []
    token_q_sites: list[dict[str, Any]] = []
    all_parse_anomalies_007_030: list[dict[str, Any]] = []

    french_or_concat_pb_zn = re.compile(r"plomb|zinc|gal[eè]ne|blende|sphal[eé]rite|pbzn|znpb|\bpb\b|\bzn\b", re.I)

    for dept in ALL_DEPTS:
        shp = layer_path(raw_dir, dept, "P_DIVERS")
        g = gpd.read_file(shp)
        descr_counts = Counter(
            "<NULL>" if d is None or (isinstance(d, float) and math.isnan(d)) else str(d)
            for d in g["DESCR"]
        )
        kept_mask = g["DESCR"].isin(MINERAL_SITE_KINDS)
        kept_df = g[kept_mask].copy().reset_index(drop=True)
        amas_df = g[g["DESCR"] == "Amas"]

        p_divers_summary[dept] = {
            "total_p_divers": int(len(g)),
            "kept_by_MINERAL_SITE_KINDS": int(kept_mask.sum()),
            "amas_count": int(len(amas_df)),
            "unmapped_descr_counts": {k: int(v) for k, v in sorted(descr_counts.items()) if k not in MINERAL_SITE_KINDS},
        }
        amas_details[dept] = [
            {
                "attr": None if row.ATTR is None or (isinstance(row.ATTR, float) and math.isnan(row.ATTR)) else str(row.ATTR),
                "parsed_substances": parse_substances(row.ATTR),
            }
            for row in amas_df.itertuples()
        ]

        # Inspect kept mineral sites for parse_substances issues
        for kept_idx, row in enumerate(kept_df.itertuples()):
            kind = MINERAL_SITE_KINDS[row.DESCR]
            attr_val = None if row.ATTR is None or (isinstance(row.ATTR, float) and math.isnan(row.ATTR)) else str(row.ATTR)
            parsed = parse_substances(attr_val)
            has_pb_zn_text = bool(attr_val and french_or_concat_pb_zn.search(attr_val))
            has_pb_zn_parsed = any(s in ("Pb", "Zn") for s in parsed)

            if "Q" in parsed:
                token_q_sites.append({
                    "dept": dept,
                    "kept_index": kept_idx,
                    "kind": kind,
                    "descr": row.DESCR,
                    "attr": attr_val,
                    "parsed": parsed,
                })

            if has_pb_zn_text and not has_pb_zn_parsed:
                item = {
                    "dept": dept,
                    "kept_index": kept_idx,
                    "kind": kind,
                    "descr": row.DESCR,
                    "attr": attr_val,
                    "parsed": parsed,
                    "x_2154": round(float(row.geometry.x), 1),
                    "y_2154": round(float(row.geometry.y), 1),
                }
                missed_pb_zn_all_depts.append(item)
                if dept in ("007", "030") and kind in ("stratiform", "occurrence"):
                    missed_pb_zn_007_030.append(item)

            if dept in ("007", "030") and attr_val:
                lower = attr_val.lower()
                anomaly_flags: list[str] = []
                if any(w in lower for w in ("plomb", "zinc", "baryte", "cuivre", "pyrite", "stibine", "fer", "argent", "fluor")):
                    if not has_pb_zn_parsed and ("plomb" in lower or "zinc" in lower):
                        anomaly_flags.append("missed_french_pb_zn")
                    elif any(w in lower for w in ("baryte", "cuivre", "pyrite", "stibine")):
                        anomaly_flags.append("missed_french_other_mineral")
                if "(" in attr_val or ")" in attr_val:
                    anomaly_flags.append("parentheses")
                if re.search(r"(?:Pb|Zn|Cu|Ba|Ag|Fe|Sb|Au)[A-Z]", attr_val):
                    anomaly_flags.append("concatenated_symbols")
                if "Q" in parsed:
                    anomaly_flags.append("non_element_Q")
                if anomaly_flags:
                    all_parse_anomalies_007_030.append({
                        "dept": dept,
                        "kept_index": kept_idx,
                        "kind": kind,
                        "attr": attr_val,
                        "parsed": parsed,
                        "flags": anomaly_flags,
                    })

    # 2c. S_SURCH across departments
    s_surch_summary: dict[str, Any] = {}
    for dept in ALL_DEPTS:
        surch_path = layer_path(raw_dir, dept, "S_SURCH")
        if surch_path.exists():
            sg = gpd.read_file(surch_path)
            s_surch_summary[dept] = {
                "exists": True,
                "polygon_count": int(len(sg)),
                "descr_counts": {str(k): int(v) for k, v in Counter(sg["DESCR"]).items()},
            }
        else:
            s_surch_summary[dept] = {"exists": False, "polygon_count": 0}

    # 2d. cmyk_to_hex edge cases in S_FGEOL and legend.json
    cmyk_stats: dict[str, Any] = {}
    for dept in ALL_DEPTS:
        fg = gpd.read_file(layer_path(raw_dir, dept, "S_FGEOL"))
        cols = ["C_FOND", "M_FOND", "J_FOND", "N_FOND"]
        neg_rows = fg[(fg[cols] < 0).any(axis=1)]
        gt100_rows = fg[(fg[cols] > 100).any(axis=1)]
        min_vals = {c: float(fg[c].min()) for c in cols}
        max_vals = {c: float(fg[c].max()) for c in cols}
        neg_codes = sorted({int(x) for x in neg_rows["CODE_LEG"].tolist()})
        cmyk_stats[dept] = {
            "polygons": int(len(fg)),
            "polygons_with_negative_cmyk": int(len(neg_rows)),
            "negative_legend_codes": neg_codes,
            "polygons_with_gt100_cmyk": int(len(gt100_rows)),
            "min_cmyk": min_vals,
            "max_cmyk": max_vals,
        }

    legend = json.loads((web_dir / "legend.json").read_text(encoding="utf-8"))
    null_color_legend = [
        {"legend_code": e["legend_code"], "notation": e["notation"], "description": e["description"]}
        for e in legend
        if e["color"] is None
    ]

    # Verify build_geology output matches legend.json
    _, rebuilt_legend = build_geology(raw_dir, "007")

    return {
        "faults_geojson": {
            "total_features": len(fault_features),
            "geometry_type_counts": dict(sorted(geom_type_counts.items())),
            "point_collapsed_count": len(point_faults),
            "point_collapsed_features": point_faults,
            "dropped_l_struct_007": {str(k): int(v) for k, v in dropped_l_struct_007.items()},
        },
        "mineral_sites_and_substances": {
            "per_dept_p_divers": p_divers_summary,
            "amas_007": amas_details["007"],
            "amas_030_pb_zn_count": sum(
                1 for x in amas_details["030"]
                if x["attr"] and french_or_concat_pb_zn.search(x["attr"])
            ),
            "amas_030_sample": amas_details["030"][:10],
            "missed_pb_zn_stratiform_or_occurrence_007_030_count": len(missed_pb_zn_007_030),
            "missed_pb_zn_stratiform_or_occurrence_007_030": missed_pb_zn_007_030,
            "missed_pb_zn_all_kinds_all_depts_count": len(missed_pb_zn_all_depts),
            "missed_pb_zn_all_kinds_all_depts": missed_pb_zn_all_depts,
            "token_Q_accepted_count": len(token_q_sites),
            "token_Q_accepted_sites": token_q_sites,
            "parse_anomalies_007_030_count": len(all_parse_anomalies_007_030),
            "parse_anomalies_007_030_samples": all_parse_anomalies_007_030,
        },
        "s_surch_ignored": s_surch_summary,
        "cmyk_to_hex": {
            "per_dept_s_fgeol": cmyk_stats,
            "legend_null_color_count": len(null_color_legend),
            "legend_null_color_entries": null_color_legend,
            "rebuilt_legend_matches_file": rebuilt_legend == legend,
            "edge_case_neg1": cmyk_to_hex(-1, 0, 0, 0),
        },
    }


# ---------------------------------------------------------------------------
# 3. ask_index.py verification
# ---------------------------------------------------------------------------
def verify_ask_index(root: Path) -> dict[str, Any]:
    raw_dir = root / "data/raw"
    web_dir = root / "web/public/data"

    ask_index = json.loads((web_dir / "ask_index.json").read_text(encoding="utf-8"))
    rebuilt_ask_index = build_ask_index(web_dir)

    geology_web = gpd.read_file(web_dir / "geology.geojson", engine="pyogrio")
    sites_web = gpd.read_file(web_dir / "mineral_sites.geojson", engine="pyogrio")
    holes = json.loads((web_dir / "boreholes.json").read_text(encoding="utf-8"))

    # Unsimplified 007 S_FGEOL
    s_fgeol_007 = gpd.read_file(layer_path(raw_dir, "007", "S_FGEOL"))
    s_fgeol_007_4326 = s_fgeol_007.to_crs(4326)

    site_hosts = ask_index["host"]["sites"]
    null_site_indices = [i for i, v in enumerate(site_hosts) if v is None]

    # Inspect site index 13 in detail
    site13_row = sites_web.iloc[13]
    site13_pt_4326 = site13_row.geometry
    site13_pt_2154 = gpd.GeoSeries([site13_pt_4326], crs=4326).to_crs(2154).iloc[0]

    # Distance to simplified geology.geojson (degrees and metres)
    geol_web_2154 = geology_web.to_crs(2154)
    dists_deg = geology_web.geometry.distance(site13_pt_4326)
    nearest_web_idx = int(dists_deg.idxmin())
    dist_web_deg = float(dists_deg.iloc[nearest_web_idx])
    dist_web_m = float(geol_web_2154.geometry.distance(site13_pt_2154).min())

    # Also match raw unrounded P_DIVERS point for site 13
    raw_sites_2154 = build_mineral_sites(raw_dir, "007").reset_index(drop=True)
    raw_site13 = raw_sites_2154.iloc[13]
    containing_unrounded_2154 = s_fgeol_007[s_fgeol_007.geometry.contains(raw_site13.geometry)]
    containing_webpt_in_2154 = s_fgeol_007[s_fgeol_007.geometry.contains(site13_pt_2154)]
    containing_webpt_in_unsimp_4326 = s_fgeol_007_4326[s_fgeol_007_4326.geometry.contains(site13_pt_4326)]

    # Check all sites and boreholes: simplified geology.geojson vs unsimplified S_FGEOL (in 4326)
    sites_unsimp_join = (
        gpd.sjoin(
            gpd.GeoDataFrame({"i": range(len(sites_web))}, geometry=sites_web.geometry, crs=4326),
            s_fgeol_007_4326[["CODE_LEG", "geometry"]],
            how="left",
            predicate="within",
        )
        .drop_duplicates("i")
        .sort_values("i")
    )
    site_host_diffs = []
    for i, (simp_code, unsimp_code) in enumerate(zip(site_hosts, sites_unsimp_join["CODE_LEG"])):
        u_val = None if unsimp_code != unsimp_code else int(unsimp_code)
        if simp_code != u_val:
            site_host_diffs.append({"site_index": i, "simplified_host": simp_code, "unsimplified_host": u_val})

    holes_pts = gpd.GeoDataFrame(
        {"i": range(len(holes)), "id": [h["id"] for h in holes]},
        geometry=gpd.points_from_xy([h["lon"] for h in holes], [h["lat"] for h in holes]),
        crs=4326,
    )
    holes_unsimp_join = (
        gpd.sjoin(holes_pts, s_fgeol_007_4326[["CODE_LEG", "geometry"]], how="left", predicate="within")
        .drop_duplicates("i")
        .sort_values("i")
    )
    hole_host_diffs = []
    for h, unsimp_code in zip(holes, holes_unsimp_join["CODE_LEG"]):
        simp_code = ask_index["host"]["boreholes"][h["id"]]
        u_val = None if unsimp_code != unsimp_code else int(unsimp_code)
        if simp_code != u_val:
            hole_host_diffs.append({"borehole_id": h["id"], "simplified_host": simp_code, "unsimplified_host": u_val})

    # District area vs bounds discrepancy
    area_keys = set(ask_index["district_area_km2"].keys())
    bounds_keys = set(ask_index["district_bounds"].keys())
    missing_from_area = sorted(bounds_keys - area_keys, key=int)

    clip = gpd.clip(geology_web[["legend_code", "geometry"]], box(*DISTRICT))
    metric = clip.to_crs(2154)
    raw_areas = metric.geometry.area.groupby(metric["legend_code"]).sum() / 1e6
    omitted_details = [
        {
            "legend_code": int(code),
            "clipped_area_km2": float(raw_areas.loc[int(code)]),
            "rounded_area_km2": round(float(raw_areas.loc[int(code)]), 2),
            "district_bounds": ask_index["district_bounds"][code],
        }
        for code in missing_from_area
    ]

    def _poly_info(df: gpd.GeoDataFrame) -> list[dict[str, Any]]:
        return [
            {
                "code_leg": int(r.CODE_LEG),
                "notation": str(r.NOTATION),
                "description": str(r.DESCR),
                "carte": str(r.CARTE),
                "area_km2": round(float(r.geometry.area / 1e6), 4),
            }
            for r in df.itertuples()
        ]

    return {
        "rebuilt_matches_ask_index": rebuilt_ask_index == ask_index,
        "boreholes_total": len(ask_index["host"]["boreholes"]),
        "boreholes_non_null": sum(1 for v in ask_index["host"]["boreholes"].values() if v is not None),
        "sites_total": len(site_hosts),
        "sites_non_null": sum(1 for v in site_hosts if v is not None),
        "null_site_indices": null_site_indices,
        "site_13": {
            "geojson_coords": [float(site13_pt_4326.x), float(site13_pt_4326.y)],
            "kind": str(site13_row["kind"]),
            "description": str(site13_row["description"]),
            "substances": str(site13_row["substances"]),
            "attr": None if site13_row["attr"] is None else str(site13_row["attr"]),
            "ask_index_host": site_hosts[13],
            "dist_to_simplified_geology_deg": dist_web_deg,
            "dist_to_simplified_geology_m": round(dist_web_m, 4),
            "nearest_simplified_legend_code": int(geology_web.iloc[nearest_web_idx]["legend_code"]),
            "nearest_simplified_notation": str(geology_web.iloc[nearest_web_idx]["notation"]),
            "unsimplified_s_fgeol_containing_raw_2154_pt": _poly_info(containing_unrounded_2154),
            "unsimplified_s_fgeol_containing_web_pt_in_2154": _poly_info(containing_webpt_in_2154),
            "unsimplified_s_fgeol_containing_web_pt_in_4326": _poly_info(containing_webpt_in_unsimp_4326),
        },
        "simplified_vs_unsimplified_site_host_diffs": site_host_diffs,
        "simplified_vs_unsimplified_hole_host_diffs": hole_host_diffs,
        "district_area_km2_count": len(area_keys),
        "district_bounds_count": len(bounds_keys),
        "codes_in_bounds_missing_from_area": missing_from_area,
        "omitted_code_areas": omitted_details,
    }


# ---------------------------------------------------------------------------
# 4. Docs, README, Prospectivity consistency & Licensing verification
# ---------------------------------------------------------------------------
# Exact port of web/src/ask/legendSearch.ts for offline Python verification
_BM25_STOP = set(
    (
        "a au aux avec ce ces dans de des du en et la le les leur par pas plus pour sur un une ou est sont qui que quel quelle quels quelles "
        "trouve trouver on il y a d l s n the of and or in on at to for from with what which where why how are is be do does this that these "
        "those there any some map largentiere ardeche district rock rocks formation formations roche roches me show tell about near around"
    ).split(" ")
)

_BM25_GLOSSARY = {
    "sandstone": ["gres"], "sandstones": ["gres"], "conglomerate": ["conglomerat"], "conglomerates": ["conglomerat"],
    "limestone": ["calcaire"], "limestones": ["calcaire"], "dolomite": ["dolomie"], "dolomites": ["dolomie"],
    "marl": ["marne"], "marls": ["marne"], "clay": ["argile"], "clays": ["argile"],
    "shale": ["schiste"], "schist": ["schiste"], "schists": ["schiste", "micaschiste"], "slate": ["schiste"],
    "granite": ["granite", "granitique"], "granites": ["granite"], "gneiss": ["gneiss"],
    "migmatite": ["migmatite"], "migmatites": ["migmatite"], "basalt": ["basalte"], "basalts": ["basalte"],
    "volcanic": ["volcanique", "basalte"], "volcaniques": ["volcanique", "basalte", "trachyte"],
    "alluvium": ["alluvion"], "alluvial": ["alluvion"], "alluvions": ["alluvion"],
    "scree": ["eboulis"], "coal": ["charbon", "houille"], "quartzite": ["quartzite"], "quartz": ["quartz"],
    "vein": ["filon"], "veins": ["filon"], "gypsum": ["gypse"],
    "triassic": ["trias"], "jurassic": ["jurassique", "lias"], "cretaceous": ["cretace"],
    "carboniferous": ["stephanien", "houiller"], "stephanian": ["stephanien"], "keuper": ["keuper"],
    "muschelkalk": ["muschelkalk"], "liassic": ["lias"], "quaternary": ["quaternaire"],
    "oldest": ["precambrien", "cambrien", "socle", "gneiss"], "basement": ["socle", "gneiss", "micaschiste"],
    "sediment": ["sedimentaire"], "sedimentary": ["sedimentaire"],
    "metamorphic": ["metamorphique", "gneiss", "micaschiste"],
    "lead": ["plomb"], "zinc": ["zinc"],
    "ore": ["mineralise", "mineralisation"], "mineralisation": ["mineralise"],
    "mineralization": ["mineralise"], "mineralised": ["mineralise"],
}


def _fold(s: str) -> str:
    stripped = "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")
    return stripped.lower().replace("œ", "oe")


def _stem(w: str) -> str:
    for end in ("iques", "ique", "euses", "euse", "eux", "ees", "ee", "es", "s", "x", "e"):
        if len(w) > len(end) + 3 and w.endswith(end):
            return w[: -len(end)]
    return w


def _words(text: str) -> list[str]:
    return [w for w in re.split(r"[^a-z0-9]+", _fold(text)) if len(w) >= 2 and w not in _BM25_STOP]


def _bm25_legend_search(legend: list[dict[str, Any]], query: str, k: int = 4) -> list[int]:
    codes = sorted(e["legend_code"] for e in legend)
    by_code = {e["legend_code"]: e for e in legend}
    docs = []
    for c in codes:
        e = by_code[c]
        docs.append(Counter(_words(f"{e.get('notation') or ''} {e['description']}")))
    lengths = [sum(d.values()) for d in docs]
    avg = sum(lengths) / len(lengths)
    k1, b = 1.2, 0.75

    terms: list[str] = []
    seen_terms: set[str] = set()
    for w in _words(query):
        for t in [_stem(w), *[_stem(g) for g in _BM25_GLOSSARY.get(w, [])]]:
            if t not in seen_terms:
                seen_terms.add(t)
                terms.append(t)

    scores = [0.0] * len(docs)
    for term in terms:
        tfs = [
            sum(n for w, n in d.items() if w == term or (len(term) >= 4 and w.startswith(term)))
            for d in docs
        ]
        df = sum(1 for tf in tfs if tf > 0)
        if df == 0:
            continue
        idf = math.log(1.0 + (len(docs) - df + 0.5) / (df + 0.5))
        for i, tf in enumerate(tfs):
            if tf:
                scores[i] += (idf * tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + (b * lengths[i]) / avg))

    ranked = sorted(
        ((s, i) for i, s in enumerate(scores) if s > 0),
        key=lambda x: (-x[0], codes[x[1]]),
    )
    return [codes[i] for _, i in ranked[:k]]


def verify_docs_data_licensing(root: Path) -> dict[str, Any]:
    web_dir = root / "web/public/data"
    legend = json.loads((web_dir / "legend.json").read_text(encoding="utf-8"))
    metadata = json.loads((web_dir / "metadata.json").read_text(encoding="utf-8"))
    fav = json.loads((web_dir / "favourability.json").read_text(encoding="utf-8"))
    prosp = json.loads((root / "data/derived/prospectivity.json").read_text(encoding="utf-8"))
    fixtures = json.loads((root / "web/src/ask/fixtures.json").read_text(encoding="utf-8"))

    # 4a. Legend text scan vs README.md:116 ("Only 13 legend texts mention mineralisation")
    def _matches_substr(sub: str) -> list[dict[str, Any]]:
        return [
            {"legend_code": e["legend_code"], "notation": e["notation"], "description": e["description"]}
            for e in legend
            if sub in e["description"].lower()
        ]

    mineralis = _matches_substr("minéralis")
    miner = _matches_substr("minér")
    minerai = _matches_substr("minerai")
    filon = _matches_substr("filon")
    pb_zn_ag_ba_f_words = [
        e["legend_code"]
        for e in legend
        if re.search(
            r"\b(?:plomb|zinc|argent|baryt\w*|fluor\w*|galène|blende|sphalérite|pb|zn|ag|ba|f)\b",
            e["description"],
            re.I,
        )
    ]

    # 4b. 9 vs 8 within-Trias discrepancy across files
    readme_lines = (root / "README.md").read_text(encoding="utf-8").splitlines()
    prosp_md_lines = (root / "docs/prospectivity.md").read_text(encoding="utf-8").splitlines()
    spike_md_lines = (root / "docs/spike-browser-llm.md").read_text(encoding="utf-8").splitlines()
    app_tsx_lines = (root / "web/src/App.tsx").read_text(encoding="utf-8").splitlines()
    ask_tsx_lines = (root / "web/src/Ask.tsx").read_text(encoding="utf-8").splitlines()
    prosp_py_lines = (root / "pipeline/src/geoviewer_pipeline/prospectivity.py").read_text(encoding="utf-8").splitlines()
    ask_py_lines = (root / "ask/src/geoviewer_ask/engine.py").read_text(encoding="utf-8").splitlines()
    ask_ts_lines = (root / "web/src/ask/engine.ts").read_text(encoding="utf-8").splitlines()

    app_sites_idx = next((i for i, l in enumerate(app_tsx_lines) if "sites_on_trias" in l), None)
    app_footer_start = next((i for i, l in enumerate(app_tsx_lines) if "<footer>" in l), None)
    app_footer_end = next((i for i, l in enumerate(app_tsx_lines) if "</footer>" in l), None)
    readme_13_idx = next((i for i, l in enumerate(readme_lines) if "Only 13 legend texts" in l), None)
    readme_auc_idx = next((i for i, l in enumerate(readme_lines) if "AUC 0.74, 8 sites" in l), None)
    readme_lic_idx = next((i for i, l in enumerate(readme_lines) if l.strip() == "## Data and licences"), None)

    within_trias_comparison = {
        "prospectivity_json_A_on_trias_sites": prosp["tests"]["A_on_trias"]["sites"],
        "prospectivity_json_sites_in_trias_cells": prosp["post_hoc"]["sites_in_trias_cells"],
        "prospectivity_json_within_trias_auc_model": round(prosp["post_hoc"]["within_trias_auc"]["model"], 4),
        "favourability_json_test": fav["test"],
        "prospectivity_py_line_335": prosp_py_lines[334].strip(),
        "readme_within_trias_line": (
            f"L{readme_auc_idx + 1}: {readme_lines[readme_auc_idx].strip()}" if readme_auc_idx is not None else None
        ),
        "docs_prospectivity_line_102": prosp_md_lines[101].strip(),
        "app_tsx_sites_on_trias_lines": (
            f"L{app_sites_idx + 1}-{app_sites_idx + 2}: " + " ".join(x.strip() for x in app_tsx_lines[app_sites_idx : app_sites_idx + 2])
            if app_sites_idx is not None
            else None
        ),
        "ask_engine_py_lines_323_324": " ".join(x.strip() for x in ask_py_lines[322:324]),
        "ask_engine_ts_lines_247_248": " ".join(x.strip() for x in ask_ts_lines[246:248]),
    }

    # 4c. 19/112 vs 23/112 in docs/spike-browser-llm.md:115
    legend_searches = fixtures["legend_searches"]
    bm25_overlap = 0
    bm25_first_hit = 0
    for query, embedded in legend_searches:
        found = _bm25_legend_search(legend, query, 4)
        bm25_overlap += sum(1 for c in found if c in embedded)
        if embedded and embedded[0] in found:
            bm25_first_hit += 1

    # 4d. 5-department deposit counts verification (README.md:175 & docs/prospectivity.md:17-23)
    units_5 = load_units(root / "data/raw", ALL_DEPTS)
    sites_5 = test_sites(root / "data/raw", units_5, ALL_DEPTS)
    # 1 km cell deduplication check (as described in docs/prospectivity.md:17)
    sites_5["cell_1km"] = [
        (int(math.floor(g.x / 1000.0)), int(math.floor(g.y / 1000.0))) for g in sites_5.geometry
    ]
    mesozoic_union = units_5[units_5["rock"].isin(["trias", "cover"])].geometry.union_all()
    sites_5["on_mesozoic"] = sites_5.geometry.distance(mesozoic_union) == 0

    def _count_table(df: gpd.GeoDataFrame) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for label, sub in [
            ("all", df),
            ("007", df[df["dept"] == "007"]),
            ("030", df[df["dept"] == "030"]),
            ("012_034_048", df[df["dept"].isin(["012", "034", "048"])]),
        ]:
            out[label] = {
                "total_pb_zn_stratiform_or_occ": int(len(sub)),
                "on_trias": int((sub["d_trias"] == 0).sum()),
                "within_250m_trias": int((sub["d_trias"] <= NEAR_TRIAS_M).sum()),
                "on_mesozoic_cover": int(sub["on_mesozoic"].sum()),
            }
        return out

    dedup_1km = sites_5.drop_duplicates(subset=["cell_1km"])

    # 4e. File sizes, gzipped size, shapefile dates across departments, quantiles
    geology_bytes = (web_dir / "geology.geojson").stat().st_size
    geology_gz_bytes = len(gzip.compress((web_dir / "geology.geojson").read_bytes(), mtime=0))
    dept_dates = {d: file_date(layer_path(root / "data/raw", d, "S_FGEOL")) for d in ALL_DEPTS}
    boreholes_built = json.loads((web_dir / "boreholes.json").read_text(encoding="utf-8"))

    # Check favourability.json thresholds & quantiles against evidence.npz
    npz = np.load(root / "data/derived/evidence.npz")
    on_map_scores = npz["score"][npz["on_map"]]
    expected_thresholds = [float(np.quantile(on_map_scores, 1 - c["top"])) for c in fav["classes"]]
    actual_thresholds = [c["min_score"] for c in fav["classes"]]
    max_thresh_diff = max(abs(a - b) for a, b in zip(expected_thresholds, actual_thresholds))

    # 4f. Licensing & attribution audit
    license_files = [
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file()
        and any(part in (".git", ".venv", "node_modules", "dist") for part in p.parts) is False
        and "docs/review" not in str(p.relative_to(root))
        and ("licen" in p.name.lower() or "copying" in p.name.lower())
    ]
    pipeline_toml = tomllib.loads((root / "pipeline/pyproject.toml").read_text(encoding="utf-8"))
    ask_toml = tomllib.loads((root / "ask/pyproject.toml").read_text(encoding="utf-8"))
    web_pkg = json.loads((root / "web/package.json").read_text(encoding="utf-8"))

    readme_text = (root / "README.md").read_text(encoding="utf-8")
    ask_tsx_text = (root / "web/src/Ask.tsx").read_text(encoding="utf-8")
    combined_llm_docs = readme_text + "\n" + ask_tsx_text
    gemma_terms_mentioned = bool(
        re.search(
            r"gemma[^.\n]*(?:licen[cs]|terms|prohibited)|(?:licen[cs]|terms)[^.\n]*gemma|"
            r"ai\.google\.dev/gemma|gemini\s+nano[^.\n]*(?:licen[cs]|terms)|"
            r"(?:licen[cs]|terms)[^.\n]*gemini\s+nano",
            combined_llm_docs,
            re.I,
        )
    )
    footer_text = (
        "\n".join(app_tsx_lines[app_footer_start : app_footer_end + 1])
        if app_footer_start is not None and app_footer_end is not None
        else ""
    )
    ign_footer_clause_has_licence = bool(re.search(r"Basemap and\s+hillshade © IGN[^;]*Licence Ouverte", footer_text))

    return {
        "legend_audit": {
            "total_entries": len(legend),
            "readme_legend_claim": (
                f"L{readme_13_idx + 1}-{readme_13_idx + 2}: " + " ".join(x.strip() for x in readme_lines[readme_13_idx : readme_13_idx + 2])
                if readme_13_idx is not None
                else None
            ),
            "contains_mineralis": [x["legend_code"] for x in mineralis],
            "contains_miner": [{"legend_code": x["legend_code"], "description": x["description"]} for x in miner],
            "contains_minerai": [{"legend_code": x["legend_code"], "description": x["description"]} for x in minerai],
            "contains_pb_zn_ag_ba_f_words": pb_zn_ag_ba_f_words,
            "contains_filon_count": len(filon),
            "contains_filon_codes": [x["legend_code"] for x in filon],
        },
        "within_trias_9_vs_8": within_trias_comparison,
        "bm25_vs_embeddings": {
            "spike_doc_line_115": spike_md_lines[114].strip(),
            "queries": len(legend_searches),
            "total_slots": len(legend_searches) * 4,
            "actual_shared_slots": bm25_overlap,
            "actual_first_hit_count": bm25_first_hit,
        },
        "five_dept_test_sites": {
            "raw_sites_table": _count_table(sites_5),
            "dedup_1km_cell_table": _count_table(dedup_1km),
            "raw_total_sites": int(len(sites_5)),
            "dedup_1km_total_sites": int(len(dedup_1km)),
        },
        "artifact_and_readme_metrics": {
            "geology_geojson_bytes": geology_bytes,
            "geology_geojson_gzip_bytes": geology_gz_bytes,
            "metadata_layers": metadata["layers"],
            "boreholes_metals_count": sum(1 for h in boreholes_built if h["purpose"] == "metals"),
            "s_fgeol_mtime_by_dept": dept_dates,
            "metadata_source_updated": metadata["source_updated"],
            "favourability_threshold_max_diff": max_thresh_diff,
            "opfs_model_bytes": 3.65e9,
        },
        "licensing": {
            "repo_license_files": license_files,
            "pipeline_pyproject_has_license": "license" in pipeline_toml.get("project", {}),
            "ask_pyproject_has_license": "license" in ask_toml.get("project", {}),
            "web_package_private": web_pkg.get("private"),
            "web_package_has_license": "license" in web_pkg,
            "prospectivity_json_has_licence_field": any(k in prosp for k in ("licence", "license", "source")),
            "favourability_json_has_licence_field": any(k in fav for k in ("licence", "license", "source")),
            "gemma_or_nano_terms_disclosed_in_readme_or_ask_tsx": gemma_terms_mentioned,
            "ign_footer_clause_explicitly_states_licence": ign_footer_clause_has_licence,
            "app_tsx_footer_line_range": (
                f"L{app_footer_start + 1}-{app_footer_end + 1}"
                if app_footer_start is not None and app_footer_end is not None
                else None
            ),
            "app_tsx_footer": footer_text,
            "readme_data_and_licences_line_range": (
                f"L{readme_lic_idx + 1}-{len(readme_lines)}" if readme_lic_idx is not None else None
            ),
            "readme_data_and_licences": "\n".join(readme_lines[readme_lic_idx:]) if readme_lic_idx is not None else None,
        },
    }


# ---------------------------------------------------------------------------
# 5. CI Workflow (.github/workflows/pages.yml) verification
# ---------------------------------------------------------------------------
def verify_ci_workflow(root: Path) -> dict[str, Any]:
    pages_path = root / ".github/workflows/pages.yml"
    lines = pages_path.read_text(encoding="utf-8").splitlines()
    numbered = [{"line": i + 1, "text": line} for i, line in enumerate(lines)]

    uses_lines = [
        {"line": i + 1, "text": line.strip()}
        for i, line in enumerate(lines)
        if "uses:" in line
    ]
    uv_run_lines = [
        {"line": i + 1, "text": line.strip(), "has_frozen_or_locked": ("--frozen" in line or "--locked" in line)}
        for i, line in enumerate(lines)
        if "uv run" in line
    ]
    curl_lines = [
        {"line": i + 1, "text": line.strip()}
        for i, line in enumerate(lines)
        if "curl " in line
    ]
    has_checksum_verification = any(
        any(tok in line.lower() for tok in ("sha256", "sha512", "shasum", "md5", "checksum"))
        for line in lines
    )
    has_paths_filter = any(
        line.strip().startswith(("paths:", "paths-ignore:"))
        for line in lines
    )
    unpinned_major_tags = [
        u for u in uses_lines
        if "@" in u["text"] and not re.search(r"@[0-9a-f]{40}\b", u["text"])
    ]

    # Verify fixtures.json coupling to build-layers / prospectivity outputs
    fixtures = json.loads((root / "web/src/ask/fixtures.json").read_text(encoding="utf-8"))
    engine_test_text = (root / "web/src/ask/engine.test.ts").read_text(encoding="utf-8")
    couples_to_public_data = (
        "public/data/" in engine_test_text
        and "fixtures.json" in engine_test_text
        and any("build-layers" in l for l in lines)
        and any("vitest run" in l for l in lines)
    )

    return {
        "pages_yml_line_count": len(lines),
        "push_branches_lines_4_7": numbered[3:7],
        "has_paths_or_paths_ignore_filter": has_paths_filter,
        "uses_actions": uses_lines,
        "unpinned_action_tags_count": len(unpinned_major_tags),
        "pipeline_uv_lock_exists": (root / "pipeline/uv.lock").exists(),
        "ask_uv_lock_exists": (root / "ask/uv.lock").exists(),
        "uv_run_invocations": uv_run_lines,
        "curl_invocations": curl_lines,
        "has_checksum_verification": has_checksum_verification,
        "cache_lines_40_52": numbered[39:52],
        "build_and_test_lines_56_77": numbered[55:77],
        "fixtures_coupling": {
            "ci_runs_build_layers_and_prospectivity_before_vitest": couples_to_public_data,
            "fixtures_items_count": len(fixtures.get("items", [])),
            "fixtures_legend_searches_count": len(fixtures.get("legend_searches", [])),
        },
    }


# ---------------------------------------------------------------------------
# Main + human-readable stdout report
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--json-out",
        type=Path,
        default=REPO_ROOT / "docs/review/artifacts/m1_pipeline_docs.json",
        help="Path to write structured JSON report",
    )
    ap.add_argument("--no-write", action="store_true", help="Print summary without writing JSON file")
    args = ap.parse_args(argv)

    result = {
        "repo_root": str(REPO_ROOT),
        "boreholes": verify_boreholes(REPO_ROOT),
        "build": verify_build(REPO_ROOT),
        "ask_index": verify_ask_index(REPO_ROOT),
        "docs_data_licensing": verify_docs_data_licensing(REPO_ROOT),
        "ci_workflow": verify_ci_workflow(REPO_ROOT),
    }

    if not args.no_write:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Emit detailed deterministic stdout log
    b = result["boreholes"]
    bd = result["build"]
    ai = result["ask_index"]
    dl = result["docs_data_licensing"]
    ci = result["ci_workflow"]

    print("=== M1 VERIFICATION: PIPELINE, DOCS, LICENSING & CI ===")
    print(f"repo_root: {result['repo_root']}")
    print("\n--- [1] BOREHOLES (boreholes.py) ---")
    print(f"raw BSS features: {b['raw_count']} (retrieved={b['snapshot_retrieved']}) -> kept: {b['kept_count']} (dropped: {b['dropped_count']})")
    print(f"rebuilt matches web/public/data/boreholes.json: {b['rebuilt_matches_built']}")
    print(f"drop reasons (exclusive): {b['drop_reasons_exclusive']}")
    print(f"collar_z_sources: {b['collar_z_sources']}")
    print(f"negative/sentinel collar_z kept ({len(b['negative_or_sentinel_collar_kept'])}):")
    for r in b["negative_or_sentinel_collar_kept"]:
        print(f"  - {r['id']} ({r['reference']}): purpose={r['purpose']}, depth={r['depth']} m, zsol={r['raw_zsol']!r}, z_bdalti={r['raw_z_bdalti']!r}, collar_z={r['collar_z']}, ({r['lon']}, {r['lat']}) [{r['commune']}]")
    print(f"has_log counts: {b['has_log_counts']}")
    print(f"inclined holes ({len(b['inclined_holes'])}): {b['inclined_holes']}")
    print(f"purposes: {b['purposes']}")
    print(f"deepest borehole: {b['deepest_borehole']}")
    print(f"props vs geometry coords: {b['props_vs_geometry_coords']}")

    print("\n--- [2] BUILD PIPELINE (build.py) ---")
    fg = bd["faults_geojson"]
    print(f"faults.geojson: total={fg['total_features']}, types={fg['geometry_type_counts']}")
    print(f"dropped L_STRUCT 007: {fg['dropped_l_struct_007']}")
    print(f"Point-collapsed faults ({fg['point_collapsed_count']}):")
    for pf in fg["point_collapsed_features"]:
        print(f"  - idx={pf['index']:5d} kind={pf['kind']:11s} cert={pf['certainty']:8s} l93_len={pf['l93_length_m']:5.3f} m coords={pf['geojson_coords']} desc={pf['description']!r}")
    ms = bd["mineral_sites_and_substances"]
    print("P_DIVERS per department:")
    for dept, info in ms["per_dept_p_divers"].items():
        print(f"  - {dept}: total={info['total_p_divers']}, kept={info['kept_by_MINERAL_SITE_KINDS']}, Amas={info['amas_count']}, unmapped={info['unmapped_descr_counts']}")
    print(f"Amas in 007: {ms['amas_007']}")
    print(f"Amas in 030 mentioning Pb/Zn: {ms['amas_030_pb_zn_count']}")
    print(f"Missed Pb/Zn stratiform/occurrence in 007+030 ({ms['missed_pb_zn_stratiform_or_occurrence_007_030_count']}):")
    for m in ms["missed_pb_zn_stratiform_or_occurrence_007_030"]:
        print(f"  - dept={m['dept']} kept_idx={m['kept_index']} kind={m['kind']} attr={m['attr']!r} parsed={m['parsed']} xy=({m['x_2154']}, {m['y_2154']})")
    print(f"Non-element 'Q' accepted sites ({ms['token_Q_accepted_count']}): {ms['token_Q_accepted_sites']}")
    print(f"S_SURCH per department: {bd['s_surch_ignored']}")
    print(f"cmyk_to_hex(-1,0,0,0) = {bd['cmyk_to_hex']['edge_case_neg1']!r}; legend null colors={bd['cmyk_to_hex']['legend_null_color_count']}: {bd['cmyk_to_hex']['legend_null_color_entries']}")
    print(f"S_FGEOL negative CMYK per dept: { {d: v['polygons_with_negative_cmyk'] for d, v in bd['cmyk_to_hex']['per_dept_s_fgeol'].items()} }")

    print("\n--- [3] ASK INDEX (ask_index.py) ---")
    print(f"rebuilt matches ask_index.json: {ai['rebuilt_matches_ask_index']}")
    print(f"boreholes host non-null: {ai['boreholes_non_null']}/{ai['boreholes_total']}")
    print(f"sites host non-null: {ai['sites_non_null']}/{ai['sites_total']}; null indices: {ai['null_site_indices']}")
    s13 = ai["site_13"]
    print(f"site 13: coords={s13['geojson_coords']} kind={s13['kind']} attr={s13['attr']!r} ask_index_host={s13['ask_index_host']}")
    print(f"  dist to simplified geology.geojson: {s13['dist_to_simplified_geology_deg']:.8e} deg ({s13['dist_to_simplified_geology_m']} m), nearest simplified={s13['nearest_simplified_legend_code']} ({s13['nearest_simplified_notation']})")
    print(f"  unsimplified 007 S_FGEOL containing site 13 (EPSG:2154 raw): {s13['unsimplified_s_fgeol_containing_raw_2154_pt']}")
    print(f"  unsimplified 007 S_FGEOL containing site 13 (EPSG:4326): {s13['unsimplified_s_fgeol_containing_web_pt_in_4326']}")
    print(f"simplified vs unsimplified site host diffs: {ai['simplified_vs_unsimplified_site_host_diffs']}")
    print(f"simplified vs unsimplified hole host diffs: {ai['simplified_vs_unsimplified_hole_host_diffs']}")
    print(f"district_area_km2={ai['district_area_km2_count']} vs district_bounds={ai['district_bounds_count']}; omitted={ai['codes_in_bounds_missing_from_area']}")
    for od in ai["omitted_code_areas"]:
        print(f"  - code {od['legend_code']}: clipped_area={od['clipped_area_km2']:.6f} km2 (rounded {od['rounded_area_km2']})")

    print("\n--- [4] DOCS, README, PROSPECTIVITY & LICENSING ---")
    la = dl["legend_audit"]
    print(f"legend entries={la['total_entries']}; README={la['readme_legend_claim']!r}")
    print(f"  contains 'minéralis': {len(la['contains_mineralis'])} -> {la['contains_mineralis']}")
    print(f"  contains 'minér': {len(la['contains_miner'])} -> {[x['legend_code'] for x in la['contains_miner']]}")
    print(f"  contains 'minerai': {len(la['contains_minerai'])} -> {[x['legend_code'] for x in la['contains_minerai']]}")
    print(f"  contains Pb/Zn/Ag/Ba/F words: {len(la['contains_pb_zn_ag_ba_f_words'])}")
    print(f"  contains 'filon': {la['contains_filon_count']} -> {la['contains_filon_codes']}")
    wt = dl["within_trias_9_vs_8"]
    print(f"9 vs 8 within-Trias: A_on_trias={wt['prospectivity_json_A_on_trias_sites']}, sites_in_trias_cells={wt['prospectivity_json_sites_in_trias_cells']}, favourability.json.test={wt['favourability_json_test']}")
    print(f"  prospectivity.py:335: {wt['prospectivity_py_line_335']}")
    print(f"  README.md: {wt['readme_within_trias_line']}")
    print(f"  App.tsx sites_on_trias: {wt['app_tsx_sites_on_trias_lines']}")
    bm = dl["bm25_vs_embeddings"]
    print(f"BM25 vs embeddinggemma: spike-browser-llm.md:115 claims 19/112 ({bm['spike_doc_line_115']!r}); actual={bm['actual_shared_slots']}/{bm['total_slots']} (first hit {bm['actual_first_hit_count']}/{bm['queries']})")
    print(f"5-dept test sites (raw): {dl['five_dept_test_sites']['raw_sites_table']}")
    print(f"5-dept test sites (1 km cell dedup): {dl['five_dept_test_sites']['dedup_1km_cell_table']}")
    am = dl["artifact_and_readme_metrics"]
    print(f"geology.geojson: {am['geology_geojson_bytes']} B ({am['geology_geojson_gzip_bytes']} B gzipped); S_FGEOL dates={am['s_fgeol_mtime_by_dept']}")
    lic = dl["licensing"]
    print(f"LICENSE files in repo: {lic['repo_license_files']}")
    print(f"package license fields: pipeline={lic['pipeline_pyproject_has_license']}, ask={lic['ask_pyproject_has_license']}, web={lic['web_package_has_license']} (private={lic['web_package_private']})")
    print(f"prospectivity.json licence field={lic['prospectivity_json_has_licence_field']}, favourability.json licence field={lic['favourability_json_has_licence_field']}")
    print(f"Gemma/Gemini Nano terms disclosed: {lic['gemma_or_nano_terms_disclosed_in_readme_or_ask_tsx']}")
    print(f"IGN footer clause explicitly states Licence Ouverte ({lic['app_tsx_footer_line_range']}): {lic['ign_footer_clause_explicitly_states_licence']}")

    print("\n--- [5] CI WORKFLOW (.github/workflows/pages.yml) ---")
    print(f"lines={ci['pages_yml_line_count']}, has_paths_filter={ci['has_paths_or_paths_ignore_filter']}, has_checksum={ci['has_checksum_verification']}")
    print(f"lockfiles: pipeline/uv.lock={ci['pipeline_uv_lock_exists']}, ask/uv.lock={ci['ask_uv_lock_exists']}")
    print(f"uv run invocations: {ci['uv_run_invocations']}")
    print(f"curl invocations: {ci['curl_invocations']}")
    print(f"unpinned actions ({ci['unpinned_action_tags_count']}): {ci['uses_actions']}")
    print(f"fixtures.json coupling: {ci['fixtures_coupling']}")

    if not args.no_write:
        print(f"\nWrote structured JSON to: {args.json_out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Deterministic Wave 2 pipeline & prospectivity edge-case verification.

Run strictly offline and read-only from pipeline/:
    PYTHONDONTWRITEBYTECODE=1 uv run --offline python ../docs/review/verify_wave2_additions.py

Outputs:
    docs/review/artifacts/m4_wave2_additions.json
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
from collections import Counter, defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from shapely import STRtree, validation
from shapely.geometry import box

from geoviewer_pipeline.ask_index import DISTRICT, host_codes
from geoviewer_pipeline.boreholes import _number, normalise, purpose
from geoviewer_pipeline.build import build_faults, layer_path
from geoviewer_pipeline.prospectivity import (
    DEPTS,
    Grid,
    build_evidence,
    class_image,
    evidence_image,
    load_units,
    rasterize_classes,
    to_web_mercator,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW = REPO_ROOT / "data" / "raw"
WEB = REPO_ROOT / "web" / "public" / "data"
ARTIFACTS = REPO_ROOT / "docs" / "review" / "artifacts"
OUT_JSON = ARTIFACTS / "m4_wave2_additions.json"
ALL_DEPTS = ("007", "012", "030", "034", "048")


def check_geology_overlaps_and_validity() -> dict:
    validity_by_dept = {}
    code_leg_dups = {}

    for d in ALL_DEPTS:
        fg = gpd.read_file(layer_path(RAW, d, "S_FGEOL"))
        raw_inv = int((~fg.geometry.is_valid).sum())
        simp = fg.geometry.simplify(10.0, preserve_topology=True)
        simp_inv = int((~simp.is_valid).sum())
        wgs = fg.copy()
        wgs["geometry"] = simp
        wgs = wgs.to_crs(4326)
        wgs_inv = int((~wgs.geometry.is_valid).sum())
        validity_by_dept[d] = {
            "total_polygons": int(len(fg)),
            "raw_2154_invalid": raw_inv,
            "simp10_2154_invalid": simp_inv,
            "simp10_4326_invalid": wgs_inv,
        }

        grp = fg.groupby("CODE_LEG").agg(
            n_notations=("NOTATION", "nunique"),
            n_descr=("DESCR", "nunique"),
            n_cmyk=("C_FOND", "nunique"),
        )
        non_uniq = grp[(grp["n_notations"] > 1) | (grp["n_descr"] > 1)]
        if len(non_uniq) > 0:
            code_leg_dups[d] = {
                int(code): fg[fg["CODE_LEG"] == code][["NOTATION", "DESCR", "C_FOND"]]
                .drop_duplicates()
                .to_dict(orient="records")
                for code in non_uniq.index
            }
        else:
            code_leg_dups[d] = {}

    # 007 raw vs simplified EPSG:2154 overlaps
    fg07 = gpd.read_file(layer_path(RAW, "007", "S_FGEOL"))
    raw_tree = STRtree(fg07.geometry.values)
    raw_pairs = raw_tree.query(fg07.geometry.values, predicate="overlaps")
    raw_overlap_count = sum(1 for i, j in zip(raw_pairs[0], raw_pairs[1]) if i < j)

    simp07 = fg07.geometry.simplify(10.0, preserve_topology=True)
    simp_tree = STRtree(simp07.values)
    simp_pairs = simp_tree.query(simp07.values, predicate="overlaps")
    simp2154_overlap_count = sum(1 for i, j in zip(simp_pairs[0], simp_pairs[1]) if i < j)

    # Built web/public/data/geology.geojson
    web_geol = gpd.read_file(WEB / "geology.geojson", engine="pyogrio")
    web_inv = int((~web_geol.geometry.is_valid).sum())
    web_tree = STRtree(web_geol.geometry.values)
    web_pairs = web_tree.query(web_geol.geometry.values, predicate="overlaps")
    web_overlap_count = sum(1 for i, j in zip(web_pairs[0], web_pairs[1]) if i < j)

    clipped = gpd.clip(web_geol[["legend_code", "geometry"]], box(*DISTRICT))

    # Site 88 multi-polygon hit in geology.geojson vs unsimplified S_FGEOL
    sites = json.loads((WEB / "mineral_sites.geojson").read_text())["features"]
    ask_idx = json.loads((WEB / "ask_index.json").read_text())
    s_pts = gpd.GeoDataFrame(
        {"i": range(len(sites))},
        geometry=gpd.points_from_xy(
            [f["geometry"]["coordinates"][0] for f in sites],
            [f["geometry"]["coordinates"][1] for f in sites],
        ),
        crs=4326,
    )
    s_join = gpd.sjoin(s_pts, web_geol[["legend_code", "geometry"]], how="left", predicate="within")
    s_multi = s_join.groupby("i")["legend_code"].agg(list)
    sites_multi = {int(i): [int(x) for x in codes] for i, codes in s_multi.items() if len(codes) > 1}

    s88_2154 = s_pts.iloc[[88]].to_crs(2154)
    s88_raw = gpd.sjoin(s88_2154, fg07[["CODE_LEG", "NOTATION", "geometry"]], how="left", predicate="within")
    site_88_unsimplified_code = int(s88_raw["CODE_LEG"].iloc[0])

    # Faults 007 empty/NA check
    faults_007 = build_faults(RAW, "007")
    faults_empty_or_na = int((faults_007.geometry.isna() | faults_007.geometry.is_empty).sum())

    assert all(
        v["raw_2154_invalid"] == 0 and v["simp10_2154_invalid"] == 0 and v["simp10_4326_invalid"] == 0
        for v in validity_by_dept.values()
    )
    assert web_inv == 0
    assert raw_overlap_count == 0
    assert simp2154_overlap_count == 13523
    assert web_overlap_count == 13522
    assert sites_multi == {88: [12, 231]}
    assert ask_idx["host"]["sites"][88] == 12
    assert site_88_unsimplified_code == 231
    assert sorted(code_leg_dups["012"].keys()) == [282]
    assert sorted(code_leg_dups["034"].keys()) == [85, 111, 112]
    assert all(len(code_leg_dups[d]) == 0 for d in ("007", "030", "048"))
    assert faults_empty_or_na == 0

    return {
        "validity_by_dept": validity_by_dept,
        "web_geology_total": int(len(web_geol)),
        "web_geology_invalid": web_inv,
        "web_geology_clip_count": int(len(clipped)),
        "raw_007_overlaps": raw_overlap_count,
        "simp10_007_2154_overlaps": simp2154_overlap_count,
        "web_geology_overlaps": web_overlap_count,
        "sites_in_multiple_polygons": sites_multi,
        "site_88_ask_index_host": int(ask_idx["host"]["sites"][88]),
        "site_88_unsimplified_host": site_88_unsimplified_code,
        "code_leg_duplicates_by_dept": code_leg_dups,
        "faults_007_empty_or_na_before_to_web": faults_empty_or_na,
    }


def check_boreholes_edge_cases() -> dict:
    snap = json.loads((REPO_ROOT / "data" / "snapshots" / "bss_largentiere.geojson").read_text())
    feats = snap["features"]
    built = json.loads((WEB / "boreholes.json").read_text())
    web_geol = gpd.read_file(WEB / "geology.geojson", engine="pyogrio")[["legend_code", "geometry"]]

    all_keys = sorted({k for f in feats for k in (f.get("properties") or {}).keys()})
    dip_az_keys = [k for k in all_keys if any(w in k.upper() for w in ("INCLIN", "OBLIQ", "DEVIA", "PENDAGE", "AZIMUT", "DIP"))]

    raw_dup_ids = {k: v for k, v in Counter(f["properties"].get("bss_id") for f in feats).items() if v > 1}
    raw_dup_refs = {k: v for k, v in Counter(f["properties"].get("reference") for f in feats).items() if v > 1}
    kept_dup_ids = {k: v for k, v in Counter(h["id"] for h in built).items() if v > 1}
    kept_dup_refs = {k: v for k, v in Counter(h["reference"] for h in built).items() if v > 1}

    coord_groups = defaultdict(list)
    for h in built:
        coord_groups[(h["lon"], h["lat"])].append(h["id"])
    dup_coords = {f"{k[0]},{k[1]}": v for k, v in coord_groups.items() if len(v) > 1}

    # Check 6-decimal rounding host shift
    raw_lonlats, kept_ids = [], []
    for f in feats:
        rec = normalise(f)
        if rec is not None:
            p = f["properties"]
            raw_lonlats.append((_number(p["longitude"]), _number(p["latitude"])))
            kept_ids.append(rec["id"])
    raw_hosts = host_codes(web_geol, raw_lonlats)
    built_hosts = host_codes(web_geol, [(h["lon"], h["lat"]) for h in built])
    built_map = {h["id"]: c for h, c in zip(built, built_hosts)}
    rounding_shifts = [
        {"id": hid, "raw_host": rh, "rounded6_host": built_map[hid]}
        for hid, rh in zip(kept_ids, raw_hosts)
        if rh != built_map[hid]
    ]

    # Purpose false-positive checks
    or_matches, fer_matches = [], []
    for f in feats:
        p = f.get("properties") or {}
        text = " ".join(str(p.get(k) or "") for k in ("recherche", "reconnaissance", "exploitation", "utilisation")).upper()
        if "OR." in text:
            or_matches.append(p.get("bss_id"))
        if "FER" in text and "FER " not in text and not text.endswith("FER") and "FER," not in text and "FER." not in text:
            fer_matches.append({"id": p.get("bss_id"), "purpose": purpose(p)})

    assert len(all_keys) == 134
    assert dip_az_keys == []
    assert not raw_dup_ids and not raw_dup_refs and not kept_dup_ids and not kept_dup_refs
    assert len(dup_coords) == 3
    assert rounding_shifts == [{"id": "BSS001ZVTY", "raw_host": 16, "rounded6_host": 20}]
    assert or_matches == [] and fer_matches == []

    return {
        "bss_property_key_count": len(all_keys),
        "dip_azimuth_keys": dip_az_keys,
        "dup_ids_refs_count": 0,
        "dup_kept_coord_groups": len(dup_coords),
        "dup_kept_coord_samples": dup_coords,
        "rounding_6dec_host_shifts": rounding_shifts,
        "purpose_false_positives": {"OR_dot": len(or_matches), "FER_substr": len(fer_matches)},
    }


def check_prospectivity_border_and_rasters() -> dict:
    units = load_units(RAW, DEPTS)
    u07 = units[units["dept"] == "007"].reset_index(drop=True)
    u30 = units[units["dept"] == "030"].reset_index(drop=True)

    tree30 = STRtree(u30.geometry.values)
    pairs = tree30.query(u07.geometry.values, predicate="intersects")
    overlap_m2 = 0.0
    mismatch_m2 = 0.0
    for i07, i30 in zip(pairs[0], pairs[1]):
        inter = u07.geometry.iloc[i07].intersection(u30.geometry.iloc[i30])
        if not inter.is_empty and inter.area > 1.0:
            area = float(inter.area)
            overlap_m2 += area
            if u07["rock"].iloc[i07] != u30["rock"].iloc[i30]:
                mismatch_m2 += area

    grid = Grid.around(tuple(units.total_bounds))
    faults = gpd.GeoDataFrame(pd.concat([build_faults(RAW, d) for d in DEPTS], ignore_index=True), crs=units.crs)
    ev_fwd = build_evidence(units, faults, grid)
    cls_fwd = rasterize_classes(units, grid)

    units_rev = gpd.GeoDataFrame(pd.concat([u30, u07], ignore_index=True), crs=units.crs)
    cls_rev = rasterize_classes(units_rev, grid)
    cls_diff_cells = int((cls_fwd != cls_rev).sum())

    # Raster exact match against disk PNGs & bounds
    dept_units = u07
    show = features.rasterize(
        ((g, 1) for g in dept_units.geometry), out_shape=grid.shape, transform=grid.transform, fill=0, dtype="uint8"
    ).astype(bool)
    sc = ev_fwd.score()
    cls_img, _ = class_image(sc, ev_fwd.on_map, show)
    ev_img = evidence_image(ev_fwd, show)
    reproj, bounds = to_web_mercator({"favourability": cls_img, "evidence": ev_img}, grid, tuple(dept_units.total_bounds))

    with rasterio.open(WEB / "favourability.png") as ds:
        fav_match = bool(np.array_equal(reproj["favourability"], ds.read()))
    with rasterio.open(WEB / "evidence.png") as ds:
        ev_match = bool(np.array_equal(reproj["evidence"], ds.read()))
    fav_json = json.loads((WEB / "favourability.json").read_text())
    bounds_match = fav_json["bounds"] == bounds

    q_host = (ev_img[..., 0] == 255).astype("float32")
    q_contact = (ev_img[..., 1] / 255.0).astype("float32")
    q_faults = (ev_img[..., 2] / 255.0).astype("float32")
    q_score = (0.5 * q_host + 0.3 * q_contact + 0.2 * q_faults).astype("float32")
    max_quant_diff = float(np.max(np.abs(q_score[show] - sc[show])))

    on_scores = sc[ev_fwd.on_map]
    zero_cells = int((on_scores == 0.0).sum())
    zero_pct = round(100.0 * zero_cells / len(on_scores), 3)

    assert cls_diff_cells == 0
    assert fav_match and ev_match and bounds_match
    assert max_quant_diff <= (0.5 * (0.5 / 255)) + 1e-6
    assert zero_cells == 345588

    return {
        "border_007_030_overlap_km2": round(overlap_m2 / 1e6, 4),
        "border_007_030_rock_mismatch_km2": round(mismatch_m2 / 1e6, 4),
        "painters_order_cls_diff_cells": cls_diff_cells,
        "favourability_png_exact_match": fav_match,
        "evidence_png_exact_match": ev_match,
        "favourability_bounds_exact_match": bounds_match,
        "evidence_uint8_max_score_diff": round(max_quant_diff, 6),
        "on_map_total_cells": int(len(on_scores)),
        "on_map_zero_score_cells": zero_cells,
        "on_map_zero_score_pct": zero_pct,
    }


def main() -> None:
    out = {
        "geology_overlaps_and_validity": check_geology_overlaps_and_validity(),
        "boreholes_edge_cases": check_boreholes_edge_cases(),
        "prospectivity_border_and_rasters": check_prospectivity_border_and_rasters(),
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    g = out["geology_overlaps_and_validity"]
    b = out["boreholes_edge_cases"]
    p = out["prospectivity_border_and_rasters"]
    print("=== WAVE 2 PIPELINE ADDITIONS VERIFICATION ===")
    print(f"Simplified geology.geojson overlaps : {g['web_geology_overlaps']} (raw 007: {g['raw_007_overlaps']}, simp10 2154: {g['simp10_007_2154_overlaps']})")
    print(f"Site 88 multi-polygon hit           : {g['sites_in_multiple_polygons']} (ask_index={g['site_88_ask_index_host']}, unsimplified={g['site_88_unsimplified_host']})")
    print(f"CODE_LEG duplicates                 : 012={list(g['code_leg_duplicates_by_dept']['012'].keys())}, 034={list(g['code_leg_duplicates_by_dept']['034'].keys())}")
    print(f"Invalid polygons (5 depts + web)    : 0 (clip count={g['web_geology_clip_count']})")
    print(f"BSS001ZVTY 6-dec rounding host shift: {b['rounding_6dec_host_shifts']}")
    print(f"007/030 painter's order diffs       : {p['painters_order_cls_diff_cells']} (overlap={p['border_007_030_overlap_km2']} km2, rock_mismatch={p['border_007_030_rock_mismatch_km2']} km2)")
    print(f"Zero-score cells on_map             : {p['on_map_zero_score_cells']} / {p['on_map_total_cells']} ({p['on_map_zero_score_pct']}%)")
    print(f"PNG & bounds exact match            : fav={p['favourability_png_exact_match']}, ev={p['evidence_png_exact_match']}, bounds={p['favourability_bounds_exact_match']}, max_q_diff={p['evidence_uint8_max_score_diff']}")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()

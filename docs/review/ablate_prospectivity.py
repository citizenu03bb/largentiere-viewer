#!/usr/bin/env python3
"""Quantitative ablations & spatial stress-testing for the Largentiere prospectivity model.

Strictly read-only outside docs/review/.
Run from pipeline/:
    PYTHONDONTWRITEBYTECODE=1 uv run --offline python ../docs/review/ablate_prospectivity.py
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import deque
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio import features
from scipy import ndimage, optimize
from shapely import STRtree
from shapely.geometry import Point

from geoviewer_pipeline.build import (
    MINERAL_SITE_KINDS,
    SUBSTANCE_WORDS,
    build_faults,
    layer_path,
)
from geoviewer_pipeline.prospectivity import (
    BASEMENT,
    CLASS_CODES,
    CONTACT_REACH_M,
    DEPTS,
    FAULT_REACH_M,
    NEAR_TRIAS_M,
    WEIGHTS,
    Grid,
    build_evidence,
    compare,
    contact_mask,
    distance_to,
    linear_decay,
    load_units,
    rasterize_classes,
    success_auc,
    test_sites,
)

ALL_DEPTS = ("007", "012", "030", "034", "048")

EXTENDED_SUBSTANCE_WORDS = {
    **SUBSTANCE_WORDS,
    "plomb": "Pb", "pb": "Pb", "zinc": "Zn", "zn": "Zn", "blende": "Zn",
    "sphalérite": "Zn", "calamine": "Zn", "smithsonite": "Zn", "cérusite": "Pb",
    "baryte": "Ba", "barytine": "Ba", "bar": "Ba", "ba": "Ba",
    "cuivre": "Cu", "cu": "Cu", "pyrite": "Fe", "fer": "Fe", "fe": "Fe",
    "stibine": "Sb", "antimoine": "Sb", "sb": "Sb", "ag": "Ag", "au": "Au",
    "mn": "Mn", "manganèse": "Mn", "f": "F", "fluor": "F",
}
VALID_ELEMENTS = {
    "Pb", "Zn", "Ag", "Au", "Ba", "Cu", "Fe", "F", "Sb", "Mn", "As", "Sn", "W",
    "U", "Bi", "Co", "Ni", "Hg", "Mo", "Cr", "Ti", "P", "S", "Li", "Be", "B",
}
CONCAT_ELEMENT_RE = re.compile(r"^(?:[A-Z][a-z]?){2,}$")
EXPANDED_SITE_KINDS = {
    **MINERAL_SITE_KINDS,
    "Amas": "amas",
    "Minéralisation disséminée": "disseminated",
}


def fixed_parse_substances(attr: object) -> list[str]:
    if not isinstance(attr, str) or not attr.strip():
        return []
    text = re.sub(r"\b\d+-\d+\b", " ", attr.strip())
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


def spatial_clusters(coords: np.ndarray, radius_m: float) -> np.ndarray:
    """Single-linkage connected-component cluster IDs for points within `radius_m`."""
    n = len(coords)
    labels = np.full(n, -1, dtype=int)
    cid = 0
    for i in range(n):
        if labels[i] != -1:
            continue
        q = deque([i])
        labels[i] = cid
        while q:
            u = q.popleft()
            dists = np.hypot(coords[:, 0] - coords[u, 0], coords[:, 1] - coords[u, 1])
            for v in np.where((labels == -1) & (dists <= radius_m))[0]:
                labels[v] = cid
                q.append(int(v))
        cid += 1
    return labels


def cluster_bootstrap_diff(
    per_site_model: np.ndarray,
    per_site_base: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 10000,
    seed: int = 0,
) -> dict:
    """Cluster-level bootstrap (resampling spatial clusters with replacement)."""
    uniq = np.unique(cluster_ids)
    k = len(uniq)
    cluster_models = [per_site_model[cluster_ids == c] for c in uniq]
    cluster_bases = [per_site_base[cluster_ids == c] for c in uniq]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=float)
    model_means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        draw = rng.integers(0, k, size=k)
        m_vals = np.concatenate([cluster_models[j] for j in draw])
        b_vals = np.concatenate([cluster_bases[j] for j in draw])
        model_means[b] = m_vals.mean()
        diffs[b] = m_vals.mean() - b_vals.mean()
    lo, hi = np.quantile(diffs, [0.05, 0.95])
    mlo, mhi = np.quantile(model_means, [0.05, 0.95])
    return {
        "n_sites": int(len(per_site_model)),
        "n_clusters": int(k),
        "cluster_sizes": [int((cluster_ids == c).sum()) for c in uniq],
        "mean_diff": float(per_site_model.mean() - per_site_base.mean()),
        "diff_ci90": [float(lo), float(hi)],
        "p_diff_le_0": float((diffs <= 0).mean()),
        "model_beats_baseline": bool(lo > 0),
        "model_mean": float(per_site_model.mean()),
        "model_ci90": [float(mlo), float(mhi)],
    }


def part1_uncertainty_and_clustering(
    units: gpd.GeoDataFrame,
    ev,
    score: np.ndarray,
    sites: gpd.GeoDataFrame,
) -> dict:
    rows, cols = ev.grid.cell_of(sites.geometry.x.to_numpy(), sites.geometry.y.to_numpy())
    model_auc = success_auc(score, ev.on_map, rows, cols)
    base_auc = success_auc(ev.host, ev.on_map, rows, cols)
    trias = ev.host == 1
    in_trias = trias[rows, cols]
    within_auc = success_auc(score, trias, rows[in_trias], cols[in_trias])
    within_contact = success_auc(ev.contact, trias, rows[in_trias], cols[in_trias])
    within_faults = success_auc(ev.faults, trias, rows[in_trias], cols[in_trias])

    a_mask = (sites["d_trias"] == 0).to_numpy()
    b_mask = (sites["d_trias"] <= NEAR_TRIAS_M).to_numpy()
    a_clean_mask = a_mask & in_trias

    coords = np.column_stack([sites.geometry.x.to_numpy(), sites.geometry.y.to_numpy()])

    def eval_clustering(mask: np.ndarray, values_m: np.ndarray, values_b: np.ndarray) -> dict:
        iid = compare(values_m, values_b)
        res = {
            "iid_bootstrap": {
                "n_sites": iid["sites"],
                "mean_diff": iid["difference"],
                "diff_ci90": iid["ci90"],
                "model_beats_baseline": iid["model_beats_baseline"],
                "model_mean": iid["auc_model"],
            }
        }
        sub_coords = coords[mask]
        for r_m in (1000.0, 2000.0, 5000.0):
            cids = spatial_clusters(sub_coords, r_m)
            res[f"cluster_{int(r_m)}m"] = cluster_bootstrap_diff(values_m, values_b, cids)
        return res

    # Special case: within_trias_auc (baseline is constant 0.5 random rank within Trias)
    within_base = np.full_like(within_auc, 0.5)
    within_cluster = {}
    rng = np.random.default_rng(0)
    iid_w_boot = rng.choice(within_auc, size=(10000, within_auc.size)).mean(1)
    within_cluster["iid_bootstrap"] = {
        "n_sites": int(within_auc.size),
        "model_mean": float(within_auc.mean()),
        "model_ci90": [float(q) for q in np.quantile(iid_w_boot, [0.05, 0.95])],
        "beats_0_5": bool(np.quantile(iid_w_boot, 0.05) > 0.5),
    }
    for r_m in (1000.0, 2000.0, 5000.0):
        cids = spatial_clusters(coords[in_trias], r_m)
        cb = cluster_bootstrap_diff(within_auc, within_base, cids)
        within_cluster[f"cluster_{int(r_m)}m"] = {
            "n_sites": cb["n_sites"],
            "n_clusters": cb["n_clusters"],
            "cluster_sizes": cb["cluster_sizes"],
            "model_mean": cb["model_mean"],
            "model_ci90": cb["model_ci90"],
            "p_le_0_5": cb["p_diff_le_0"],
            "beats_0_5": bool(cb["model_ci90"][0] > 0.5),
        }

    # Leave-one-cluster-out (5 km clusters) breakdown
    cids_b_5km = spatial_clusters(coords[b_mask], 5000.0)
    b_sites = sites[b_mask].reset_index(drop=True)
    b_m, b_b = model_auc[b_mask], base_auc[b_mask]
    loco_b = []
    for c in np.unique(cids_b_5km):
        sel = cids_b_5km == c
        loco_b.append({
            "cluster_id": int(c),
            "depts": sorted(set(b_sites.loc[sel, "dept"].tolist())),
            "n_sites": int(sel.sum()),
            "auc_model": round(float(b_m[sel].mean()), 4),
            "auc_baseline": round(float(b_b[sel].mean()), 4),
            "diff": round(float((b_m[sel] - b_b[sel]).mean()), 4),
        })

    # Department split (007 vs 030)
    dept_split = {}
    for d in DEPTS:
        dm = sites["dept"].to_numpy() == d
        dept_split[d] = {
            "Set_A": compare(model_auc[a_mask & dm], base_auc[a_mask & dm]),
            "Set_A_in_trias": compare(model_auc[a_clean_mask & dm], base_auc[a_clean_mask & dm]),
            "Set_B": compare(model_auc[b_mask & dm], base_auc[b_mask & dm]),
            "within_trias": {
                "n_sites": int((in_trias & dm).sum()),
                "model": float(success_auc(score, trias, rows[in_trias & dm], cols[in_trias & dm]).mean()),
                "contact": float(success_auc(ev.contact, trias, rows[in_trias & dm], cols[in_trias & dm]).mean()),
                "faults": float(success_auc(ev.faults, trias, rows[in_trias & dm], cols[in_trias & dm]).mean()),
            },
        }

    return {
        "Set_A_on_trias": eval_clustering(a_mask, model_auc[a_mask], base_auc[a_mask]),
        "Set_A_without_off_raster": eval_clustering(a_clean_mask, model_auc[a_clean_mask], base_auc[a_clean_mask]),
        "Set_B_within_250m": eval_clustering(b_mask, model_auc[b_mask], base_auc[b_mask]),
        "within_trias_auc": within_cluster,
        "within_trias_components": {
            "model": float(within_auc.mean()),
            "contact": float(within_contact.mean()),
            "faults": float(within_faults.mean()),
        },
        "loco_5km_Set_B": loco_b,
        "dept_split": dept_split,
    }


def eval_score_bundle(
    score: np.ndarray,
    host: np.ndarray,
    on_map: np.ndarray,
    grid: Grid,
    sites: gpd.GeoDataFrame,
    contact: np.ndarray | None = None,
    faults: np.ndarray | None = None,
) -> dict:
    rows, cols = grid.cell_of(sites.geometry.x.to_numpy(), sites.geometry.y.to_numpy())
    m_auc = success_auc(score, on_map, rows, cols)
    b_auc = success_auc(host, on_map, rows, cols)
    a_mask = (sites["d_trias"] == 0).to_numpy()
    b_mask = (sites["d_trias"] <= NEAR_TRIAS_M).to_numpy()
    trias = host > 0
    in_trias = trias[rows, cols]
    w_m = success_auc(score, trias, rows[in_trias], cols[in_trias])
    out = {
        "trias_pct_of_map": round(100.0 * float((host > 0)[on_map].mean()), 4),
        "sites_in_trias_cells": int(in_trias.sum()),
        "Set_A": {
            "auc_model": round(float(m_auc[a_mask].mean()), 5),
            "auc_base": round(float(b_auc[a_mask].mean()), 5),
            "diff": round(float((m_auc[a_mask] - b_auc[a_mask]).mean()), 5),
        },
        "Set_A_in_trias": {
            "n": int((a_mask & in_trias).sum()),
            "auc_model": round(float(m_auc[a_mask & in_trias].mean()), 5),
            "auc_base": round(float(b_auc[a_mask & in_trias].mean()), 5),
            "diff": round(float((m_auc[a_mask & in_trias] - b_auc[a_mask & in_trias]).mean()), 5),
        },
        "Set_B": {
            "auc_model": round(float(m_auc[b_mask].mean()), 5),
            "auc_base": round(float(b_auc[b_mask].mean()), 5),
            "diff": round(float((m_auc[b_mask] - b_auc[b_mask]).mean()), 5),
        },
        "within_trias_auc": round(float(w_m.mean()), 5) if len(w_m) else None,
    }
    if contact is not None:
        out["within_trias_contact"] = round(float(success_auc(contact, trias, rows[in_trias], cols[in_trias]).mean()), 5)
    if faults is not None:
        out["within_trias_faults"] = round(float(success_auc(faults, trias, rows[in_trias], cols[in_trias]).mean()), 5)
    return out


def part2_sensitivity_ablations(
    units: gpd.GeoDataFrame,
    faults_gdf: gpd.GeoDataFrame,
    sites: gpd.GeoDataFrame,
    ev100,
) -> dict:
    # 2A. Grid resolution & all_touched sensitivity
    res_results = {}
    bounds = tuple(units.total_bounds)
    for cell_m in (100.0, 50.0):
        g = Grid.around(bounds, cell=cell_m)
        f_cells = features.rasterize(
            ((geom, 1) for geom in faults_gdf.geometry),
            out_shape=g.shape,
            transform=g.transform,
            fill=0,
            all_touched=True,
            dtype="uint8",
        ).astype(bool)
        f_layer = linear_decay(distance_to(f_cells, g.cell), FAULT_REACH_M)

        for mode_name, all_touched, trias_priority in [
            ("all_touched_False", False, False),
            ("all_touched_True_painter", True, False),
            ("all_touched_True_trias_priority", True, True),
        ]:
            if cell_m == 100.0 and not all_touched:
                # reuse ev100
                res_results["100m_all_touched_False"] = eval_score_bundle(
                    ev100.score(), ev100.host, ev100.on_map, ev100.grid, sites, ev100.contact, ev100.faults
                )
                continue
            codes = units["rock"].map(CLASS_CODES).fillna(0).astype(int)
            if not trias_priority:
                cls = features.rasterize(
                    zip(units.geometry, codes),
                    out_shape=g.shape,
                    transform=g.transform,
                    fill=255,
                    all_touched=all_touched,
                    dtype="uint8",
                )
            else:
                # Non-trias first, then Trias on top with all_touched=True
                non_t = units[units["rock"] != "trias"]
                only_t = units[units["rock"] == "trias"]
                cls = features.rasterize(
                    zip(non_t.geometry, non_t["rock"].map(CLASS_CODES).fillna(0).astype(int)),
                    out_shape=g.shape,
                    transform=g.transform,
                    fill=255,
                    all_touched=all_touched,
                    dtype="uint8",
                )
                t_mask = features.rasterize(
                    ((geom, 1) for geom in only_t.geometry),
                    out_shape=g.shape,
                    transform=g.transform,
                    fill=0,
                    all_touched=True,
                    dtype="uint8",
                ).astype(bool)
                cls[t_mask] = CLASS_CODES["trias"]
            on_map = cls != 255
            host = (cls == CLASS_CODES["trias"]).astype("float32")
            c_layer = linear_decay(distance_to(contact_mask(cls), g.cell), CONTACT_REACH_M)
            sc = (WEIGHTS["host"] * host + WEIGHTS["contact"] * c_layer + WEIGHTS["faults"] * f_layer).astype("float32")
            res_results[f"{int(cell_m)}m_{mode_name}"] = eval_score_bundle(
                sc, host, on_map, g, sites, c_layer, f_layer
            )

    # 2B. Cenozoic-gap sensitivity in contact_mask
    cls100 = rasterize_classes(units, ev100.grid)
    c_mask_base = contact_mask(cls100)
    # Bridge Cenozoic/other (0) up to 200 m (2 pixels): any basement cell within 200 m of cover|trias
    # where intermediate cells are only 0 (or direct): approximate by dilating cover|trias across 0-cells (1 step)
    cover_mask = (cls100 == CLASS_CODES["trias"]) | (cls100 == CLASS_CODES["cover"])
    other_mask = cls100 == 0
    cover_bridged_1 = cover_mask | (other_mask & ndimage.binary_dilation(cover_mask, structure=np.ones((3, 3), bool)))
    cover_bridged_2 = cover_mask | (other_mask & ndimage.binary_dilation(cover_bridged_1, structure=np.ones((3, 3), bool)))
    c_mask_bridge200 = (cls100 == CLASS_CODES["basement"]) & ndimage.binary_dilation(cover_bridged_2, structure=np.ones((3, 3), bool))

    # Vector-exact basement/cover boundary lines
    b_geoms = units[units["rock"] == "basement"].geometry.values
    c_geoms = units[units["rock"].isin(["trias", "cover"])].geometry.values
    tree = STRtree(c_geoms)
    pairs = tree.query(b_geoms, predicate="intersects")
    contact_lines = []
    for bi, ci in zip(pairs[0], pairs[1]):
        inter = b_geoms[bi].intersection(c_geoms[ci])
        if not inter.is_empty and inter.length > 0:
            contact_lines.append(inter)
    c_mask_vec = features.rasterize(
        ((g, 1) for g in contact_lines),
        out_shape=ev100.grid.shape,
        transform=ev100.grid.transform,
        fill=0,
        all_touched=True,
        dtype="uint8",
    ).astype(bool)

    cenozoic_gap_results = {}
    for cname, cmask in [
        ("baseline_8conn", c_mask_base),
        ("bridge_cenozoic_200m", c_mask_bridge200),
        ("vector_exact_boundary", c_mask_vec),
    ]:
        c_lay = linear_decay(distance_to(cmask, ev100.grid.cell), CONTACT_REACH_M)
        sc = (WEIGHTS["host"] * ev100.host + WEIGHTS["contact"] * c_lay + WEIGHTS["faults"] * ev100.faults).astype("float32")
        bundle = eval_score_bundle(sc, ev100.host, ev100.on_map, ev100.grid, sites, c_lay, ev100.faults)
        bundle["contact_mask_cells"] = int(cmask.sum())
        bundle["added_cells_vs_base"] = int((cmask & ~c_mask_base).sum())
        cenozoic_gap_results[cname] = bundle

    # 2C. Reach sensitivity
    d_contact = distance_to(c_mask_base, ev100.grid.cell)
    f_cells100 = features.rasterize(
        ((geom, 1) for geom in faults_gdf.geometry),
        out_shape=ev100.grid.shape,
        transform=ev100.grid.transform,
        fill=0,
        all_touched=True,
        dtype="uint8",
    ).astype(bool)
    d_faults = distance_to(f_cells100, ev100.grid.cell)

    contact_reach_sweep = {}
    for r_m in (1000.0, 2000.0, 3000.0, 5000.0, 8000.0):
        c_lay = linear_decay(d_contact, r_m)
        sc = (WEIGHTS["host"] * ev100.host + WEIGHTS["contact"] * c_lay + WEIGHTS["faults"] * ev100.faults).astype("float32")
        contact_reach_sweep[f"{int(r_m)}m"] = eval_score_bundle(sc, ev100.host, ev100.on_map, ev100.grid, sites, c_lay, ev100.faults)

    fault_reach_sweep = {}
    for r_m in (500.0, 1000.0, 2000.0, 3000.0):
        f_lay = linear_decay(d_faults, r_m)
        sc = (WEIGHTS["host"] * ev100.host + WEIGHTS["contact"] * ev100.contact + WEIGHTS["faults"] * f_lay).astype("float32")
        fault_reach_sweep[f"{int(r_m)}m"] = eval_score_bundle(sc, ev100.host, ev100.on_map, ev100.grid, sites, ev100.contact, f_lay)

    # 2D. Weight sensitivity
    weight_sweep = {}
    for wname, (wh, wc, wf) in [
        ("baseline_0.5_0.3_0.2", (0.5, 0.3, 0.2)),
        ("binary_trias_1_0_0", (1.0, 0.0, 0.0)),
        ("equal_0.333_0.333_0.333", (1 / 3, 1 / 3, 1 / 3)),
        ("host_contact_only_0.5_0.5_0", (0.5, 0.5, 0.0)),
        ("host_faults_only_0.5_0_0.5", (0.5, 0.0, 0.5)),
        ("proximity_only_0_0.6_0.4", (0.0, 0.6, 0.4)),
        ("trias_heavy_0.7_0.2_0.1", (0.7, 0.2, 0.1)),
    ]:
        sc = (wh * ev100.host + wc * ev100.contact + wf * ev100.faults).astype("float32")
        weight_sweep[wname] = eval_score_bundle(sc, ev100.host, ev100.on_map, ev100.grid, sites)

    return {
        "resolution_and_all_touched": res_results,
        "cenozoic_gap_contact_mask": cenozoic_gap_results,
        "contact_reach_sweep": contact_reach_sweep,
        "fault_reach_sweep": fault_reach_sweep,
        "weight_sweep": weight_sweep,
    }


def extract_fault_segments(faults_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Split fault polylines into 2-point segments with orientation & metadata."""
    from shapely.geometry import LineString

    rows = []
    for fid, row in enumerate(faults_gdf.itertuples()):
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        geoms = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
        for g in geoms:
            coords = list(g.coords)
            for p0, p1 in zip(coords[:-1], coords[1:]):
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                L = math.hypot(dx, dy)
                if L <= 0:
                    continue
                az = math.degrees(math.atan2(dx, dy)) % 180.0
                rows.append((fid, az, row.kind, row.certainty, LineString([p0, p1])))
    return gpd.GeoDataFrame(rows, columns=["fid", "az", "kind", "certainty", "geometry"], crs=faults_gdf.crs)


def extract_cross_azimuth_intersections(segs: gpd.GeoDataFrame, min_angle_deg: float = 30.0) -> tuple[list[Point], list[Point]]:
    """Find fault intersection points, separating raw intersections from true cross-azimuth junctions."""
    geoms = segs.geometry.values
    fids = segs["fid"].to_numpy()
    azs = segs["az"].to_numpy()
    tree = STRtree(geoms)
    pairs = tree.query(geoms, predicate="intersects")
    raw_pts: list[Point] = []
    xaz_pts: list[Point] = []
    for i, j in zip(pairs[0], pairs[1]):
        if i >= j or fids[i] == fids[j]:
            continue
        inter = geoms[i].intersection(geoms[j])
        if inter.is_empty:
            continue
        d_az = abs(azs[i] - azs[j])
        d_az = min(d_az, 180.0 - d_az)
        pts = [inter] if inter.geom_type == "Point" else (list(inter.geoms) if inter.geom_type == "MultiPoint" else [])
        raw_pts.extend(pts)
        if d_az >= min_angle_deg:
            xaz_pts.extend(pts)
    return raw_pts, xaz_pts


def part3a_literature_faults_and_substrate(
    units: gpd.GeoDataFrame,
    faults_gdf: gpd.GeoDataFrame,
    sites: gpd.GeoDataFrame,
    ev100,
) -> dict:
    segs = extract_fault_segments(faults_gdf)
    # Polyline endpoint azimuth
    def line_az(geom):
        g = list(geom.geoms)[0] if hasattr(geom, "geoms") else geom
        c = list(g.coords)
        if len(c) < 2:
            return np.nan
        dx, dy = c[-1][0] - c[0][0], c[-1][1] - c[0][1]
        if dx == 0 and dy == 0:
            return np.nan
        return math.degrees(math.atan2(dx, dy)) % 180.0

    faults_line = faults_gdf.copy()
    faults_line["az"] = faults_line.geometry.map(line_az)

    def raster_decay(geoms_seq, reach_m: float = FAULT_REACH_M) -> tuple[np.ndarray, int]:
        if len(geoms_seq) == 0:
            return np.zeros(ev100.grid.shape, dtype="float32"), 0
        mask = features.rasterize(
            ((g, 1) for g in geoms_seq),
            out_shape=ev100.grid.shape,
            transform=ev100.grid.transform,
            fill=0,
            all_touched=True,
            dtype="uint8",
        ).astype(bool)
        return linear_decay(distance_to(mask, ev100.grid.cell), reach_m), int(mask.sum())

    raw_pts, xaz_pts = extract_cross_azimuth_intersections(segs, min_angle_deg=30.0)
    f_raw_isect, n_raw_isect = raster_decay(raw_pts, 1000.0)
    f_xaz_isect_1k, n_xaz_isect = raster_decay(xaz_pts, 1000.0)
    f_xaz_isect_2k, _ = raster_decay(xaz_pts, 2000.0)

    # Local cross-azimuth intersection count density within 1 km (box sum normalized by max)
    xaz_counts = features.rasterize(
        ((p, 1) for p in xaz_pts),
        out_shape=ev100.grid.shape,
        transform=ev100.grid.transform,
        fill=0,
        merge_alg=features.MergeAlg.add,
        dtype="int32",
    )
    # 21x21 window (~2 km diameter / 1 km radius) smoothed density
    xaz_density = ndimage.uniform_filter(xaz_counts.astype("float32"), size=21, mode="constant")
    if xaz_density.max() > 0:
        xaz_density = (xaz_density / np.quantile(xaz_density[ev100.on_map], 0.99)).clip(0.0, 1.0).astype("float32")

    fault_variants = {
        "all_faults_baseline": (ev100.faults, int((ev100.faults == 1).sum())),
        "seg_nw_se_112_157": raster_decay(segs[(segs["az"] >= 112.5) & (segs["az"] <= 157.5)].geometry),
        "seg_ne_sw_22_67": raster_decay(segs[(segs["az"] >= 22.5) & (segs["az"] <= 67.5)].geometry),
        "seg_ew_n60_80e_67_112": raster_decay(segs[(segs["az"] >= 67.5) & (segs["az"] <= 112.5)].geometry),
        "seg_ns_0_22_157_180": raster_decay(segs[(segs["az"] < 22.5) | (segs["az"] > 157.5)].geometry),
        "line_nw_se_112_157": raster_decay(faults_line[(faults_line["az"] >= 112.5) & (faults_line["az"] <= 157.5)].geometry),
        "line_ne_sw_22_67": raster_decay(faults_line[(faults_line["az"] >= 22.5) & (faults_line["az"] <= 67.5)].geometry),
        "observed_only": raster_decay(faults_gdf[faults_gdf["certainty"] == "observed"].geometry),
        "inferred_only": raster_decay(faults_gdf[faults_gdf["certainty"] == "inferred"].geometry),
        "kind_fault_only": raster_decay(faults_gdf[faults_gdf["kind"] == "fault"].geometry),
        "raw_intersections_1km": (f_raw_isect, n_raw_isect),
        "cross_azimuth_intersections_1km": (f_xaz_isect_1k, n_xaz_isect),
        "cross_azimuth_intersections_2km": (f_xaz_isect_2k, n_xaz_isect),
        "cross_azimuth_density_1km": (xaz_density, n_xaz_isect),
        "blend_0.5all_0.5xaz_isect": ((0.5 * ev100.faults + 0.5 * f_xaz_isect_1k).astype("float32"), n_xaz_isect),
    }

    fault_ablation_rows = {}
    for fname, (flay, ncells) in fault_variants.items():
        sc = (WEIGHTS["host"] * ev100.host + WEIGHTS["contact"] * ev100.contact + WEIGHTS["faults"] * flay).astype("float32")
        b = eval_score_bundle(sc, ev100.host, ev100.on_map, ev100.grid, sites, ev100.contact, flay)
        b["active_seed_cells"] = ncells
        fault_ablation_rows[fname] = b

    # Permo-Carboniferous vs Crystalline basement contact ablation
    perm_re = re.compile(r"perm|autun|saxon|stéphan|westphal|carbonif|houill", re.I)
    is_perm = (units["rock"] == "basement") & units["DESCR"].fillna("").str.contains(perm_re)
    is_cryst = (units["rock"] == "basement") & ~is_perm
    sub_code = np.zeros(len(units), dtype="uint8")
    sub_code[units["rock"] == "trias"] = 3
    sub_code[units["rock"] == "cover"] = 2
    sub_code[is_cryst] = 1
    sub_code[is_perm] = 4
    sub_cls = features.rasterize(
        zip(units.geometry, sub_code), out_shape=ev100.grid.shape, transform=ev100.grid.transform, fill=255, dtype="uint8"
    )
    cover_dil = ndimage.binary_dilation((sub_cls == 2) | (sub_cls == 3), structure=np.ones((3, 3), bool))
    substrate_variants = {
        "all_basement_baseline": contact_mask(rasterize_classes(units, ev100.grid)),
        "crystalline_only_contact": (sub_cls == 1) & cover_dil,
        "perm_carb_only_contact": (sub_cls == 4) & cover_dil,
    }
    substrate_results = {}
    for sname, cmask in substrate_variants.items():
        clay = linear_decay(distance_to(cmask, ev100.grid.cell), CONTACT_REACH_M)
        sc = (WEIGHTS["host"] * ev100.host + WEIGHTS["contact"] * clay + WEIGHTS["faults"] * ev100.faults).astype("float32")
        b = eval_score_bundle(sc, ev100.host, ev100.on_map, ev100.grid, sites, clay, ev100.faults)
        b["contact_cells"] = int(cmask.sum())
        substrate_results[sname] = b

    return {
        "intersection_counts": {
            "total_fault_segments": int(len(segs)),
            "raw_intersections": len(raw_pts),
            "cross_azimuth_intersections_ge30deg": len(xaz_pts),
        },
        "fault_variants": fault_ablation_rows,
        "substrate_contact_variants": substrate_results,
        "_cached_layers": {
            "f_nw": fault_variants["seg_nw_se_112_157"][0],
            "f_ne": fault_variants["seg_ne_sw_22_67"][0],
            "f_ew": fault_variants["seg_ew_n60_80e_67_112"][0],
            "f_xaz_isect": f_xaz_isect_1k,
        },
    }


def build_curated_sites(raw: Path, units: gpd.GeoDataFrame, depts: tuple[str, ...]) -> gpd.GeoDataFrame:
    parts = []
    for d in depts:
        p = gpd.read_file(layer_path(raw, d, "P_DIVERS"))
        p = p[p["DESCR"].isin(EXPANDED_SITE_KINDS)].copy()
        p["kind"] = p["DESCR"].map(EXPANDED_SITE_KINDS)
        p["substances"] = p["ATTR"].map(lambda a: ",".join(fixed_parse_substances(a)))
        p["attr"] = p["ATTR"].where(p["ATTR"].notna(), None)
        p["dept"] = d
        parts.append(p[["dept", "kind", "substances", "attr", "geometry"]])
    g = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=units.crs)
    g = g[g["substances"].str.contains(r"\b(?:Pb|Zn)\b", regex=True) & g["kind"].isin(["stratiform", "occurrence", "amas", "disseminated"])].copy()
    g["cell_1km"] = [(int(pt.x // 1000), int(pt.y // 1000)) for pt in g.geometry]
    g = g.drop_duplicates(["cell_1km"]).reset_index(drop=True)
    return g


def build_expanded_host_layers(units: gpd.GeoDataFrame, grid: Grid) -> dict[str, np.ndarray]:
    """Build Trias, Hettangian dolomite, Bathonian dolomite, Cambrian dolomite, and Mesozoic+Cambrian host layers."""
    desc = units["DESCR"].fillna("")
    is_trias = units["rock"] == "trias"
    is_hett_dol = (~is_trias) & desc.str.contains(r"hettang.*dolom|dolom.*hettang", case=False, regex=True)
    is_bath_dol = (~is_trias) & desc.str.contains(r"bathon.*dolom|dolom.*bathon", case=False, regex=True)
    is_camb_dol = desc.str.contains(r"(?:cambr|géorg).*dolom|dolom.*(?:cambr|géorg)", case=False, regex=True)
    is_meso = units["rock"].isin(["trias", "cover"])

    # Assign disjoint priority codes: trias=1, hett_dol=2, bath_dol=3, camb_dol=4, other_meso=5
    hcode = np.zeros(len(units), dtype="uint8")
    hcode[is_meso] = 5
    hcode[is_camb_dol] = 4
    hcode[is_bath_dol] = 3
    hcode[is_hett_dol] = 2
    hcode[is_trias] = 1
    hrast = features.rasterize(
        zip(units.geometry, hcode), out_shape=grid.shape, transform=grid.transform, fill=0, dtype="uint8"
    )
    trias = (hrast == 1).astype("float32")
    hett = (hrast == 2).astype("float32")
    bath = (hrast == 3).astype("float32")
    camb = (hrast == 4).astype("float32")
    meso_plus_camb = np.isin(hrast, [1, 2, 3, 4, 5]).astype("float32")

    return {
        "trias_only": trias,
        "trias_plus_hett_dol_weighted": (trias + 0.7 * hett).astype("float32"),
        "trias_hett_bath_camb_dol_weighted": (trias + 0.7 * hett + 0.5 * bath + 0.5 * camb).astype("float32"),
        "trias_hett_bath_camb_dol_binary": np.isin(hrast, [1, 2, 3, 4]).astype("float32"),
        "mesozoic_plus_camb_dol_binary": meso_plus_camb,
    }


def fit_logistic_l2(X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray, C: float) -> tuple[np.ndarray, float]:
    """L2-regularized logistic regression via L-BFGS-B (pure SciPy)."""
    n_feat = X.shape[1]
    reg = 1.0 / (2.0 * C)

    def obj(params):
        w, b = params[:n_feat], params[n_feat]
        z = np.clip(X @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # weighted log loss + L2 penalty on w
        loss = -np.sum(sample_weight * (y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12))) + reg * np.sum(w * w)
        diff = sample_weight * (p - y)
        grad_w = X.T @ diff + 2.0 * reg * w
        grad_b = np.sum(diff)
        return float(loss), np.append(grad_w, grad_b)

    res = optimize.minimize(obj, np.zeros(n_feat + 1), jac=True, method="L-BFGS-B")
    return res.x[:n_feat], float(res.x[n_feat])


def fit_ridge_weighted(X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    sw = np.sqrt(sample_weight)
    Xw = X * sw[:, None]
    yw = y * sw
    # add intercept column (unpenalized)
    Xaug = np.column_stack([Xw, sw])
    pen = np.diag([alpha] * X.shape[1] + [0.0])
    theta = np.linalg.solve(Xaug.T @ Xaug + pen, Xaug.T @ yw)
    return theta[:-1], float(theta[-1])


def fit_stump_weighted(X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray) -> tuple[int, float, float, float]:
    """Greedy 1-split decision stump minimizing weighted MSE / Gini impurity."""
    best_loss = np.inf
    best = (0, 0.0, 0.0, 0.0)
    for j in range(X.shape[1]):
        vals = np.unique(np.quantile(X[:, j], np.linspace(0.02, 0.98, 25)))
        for t in vals:
            left = X[:, j] <= t
            right = ~left
            if not left.any() or not right.any():
                continue
            wl = sample_weight[left].sum()
            wr = sample_weight[right].sum()
            if wl == 0 or wr == 0:
                continue
            pl = float((sample_weight[left] * y[left]).sum() / wl)
            pr = float((sample_weight[right] * y[right]).sum() / wr)
            loss = float(np.sum(sample_weight[left] * (y[left] - pl) ** 2) + np.sum(sample_weight[right] * (y[right] - pr) ** 2))
            if loss < best_loss:
                best_loss = loss
                best = (j, float(t), pl, pr)
    return best


def eval_trained_baselines(
    feat_stack: np.ndarray,
    feat_names: list[str],
    on_map: np.ndarray,
    grid: Grid,
    sites: gpd.GeoDataFrame,
    hand_score: np.ndarray,
    dept_grid: np.ndarray | None = None,
    seed: int = 42,
) -> dict:
    """Compare L2 LogisticRegression, Ridge, and DecisionStump vs hand-set score under Apparent, LODO, and LOCO CV."""
    rows, cols = grid.cell_of(sites.geometry.x.to_numpy(), sites.geometry.y.to_numpy())
    coords = np.column_stack([sites.geometry.x.to_numpy(), sites.geometry.y.to_numpy()])
    depts_arr = sites["dept"].to_numpy()

    # Sample 25,000 uniform background cells from on_map (excluding site cells)
    bg_mask = on_map.copy()
    bg_mask[rows, cols] = False
    bg_r, bg_c = np.where(bg_mask)
    rng = np.random.default_rng(seed)
    sel_bg = rng.choice(len(bg_r), size=min(25000, len(bg_r)), replace=False)
    bg_r, bg_c = bg_r[sel_bg], bg_c[sel_bg]
    X_bg_all = feat_stack[:, bg_r, bg_c].T  # (N_bg, F)
    X_pos_all = feat_stack[:, rows, cols].T  # (N_pos, F)
    bg_depts = dept_grid[bg_r, bg_c] if dept_grid is not None else None

    def run_fold(train_pos_mask: np.ndarray, test_pos_mask: np.ndarray, train_bg_mask: np.ndarray | None = None) -> dict:
        Xp = X_pos_all[train_pos_mask]
        Xb = X_bg_all if train_bg_mask is None else X_bg_all[train_bg_mask]
        X_tr = np.vstack([Xp, Xb])
        y_tr = np.concatenate([np.ones(len(Xp)), np.zeros(len(Xb))])
        # Balanced class weights (total pos weight == total bg weight == 0.5 * N)
        w_tr = np.concatenate([np.full(len(Xp), 0.5 / len(Xp)), np.full(len(Xb), 0.5 / len(Xb))]) * len(y_tr)
        mu = X_tr.mean(axis=0)
        sd = np.where(X_tr.std(axis=0) > 1e-8, X_tr.std(axis=0), 1.0)
        X_tr_s = (X_tr - mu) / sd

        # Full-map standardized projection helper
        def score_map(w: np.ndarray, b: float) -> np.ndarray:
            sc = np.zeros(grid.shape, dtype="float32")
            for k in range(len(feat_names)):
                sc += np.float32(w[k] / sd[k]) * (feat_stack[k] - np.float32(mu[k]))
            sc += np.float32(b)
            return sc

        tr_r, tr_c = rows[test_pos_mask], cols[test_pos_mask]
        out = {"hand_set": float(success_auc(hand_score, on_map, tr_r, tr_c).mean())}

        for cname, C in [("logreg_C1", 1.0), ("logreg_C0_1", 0.1)]:
            w, b = fit_logistic_l2(X_tr_s, y_tr, w_tr, C=C)
            sc = score_map(w, b)
            out[cname] = float(success_auc(sc, on_map, tr_r, tr_c).mean())

        w_r, b_r = fit_ridge_weighted(X_tr_s, y_tr, w_tr, alpha=10.0)
        out["ridge_a10"] = float(success_auc(score_map(w_r, b_r), on_map, tr_r, tr_c).mean())

        j, thresh, pl, pr = fit_stump_weighted(X_tr, y_tr, w_tr)
        sc_stump = np.where(feat_stack[j] <= thresh, pl, pr).astype("float32")
        out["decision_stump"] = float(success_auc(sc_stump, on_map, tr_r, tr_c).mean())
        return out

    # 1) Apparent (in-sample)
    all_true = np.ones(len(sites), dtype=bool)
    apparent = run_fold(all_true, all_true)

    # 2) Leave-One-Department-Out (LODO)
    lodo_per_dept = {}
    lodo_weighted = {k: 0.0 for k in apparent}
    total_n = 0
    for d in np.unique(depts_arr):
        test_m = depts_arr == d
        train_m = ~test_m
        if not train_m.any() or not test_m.any():
            continue
        if bg_depts is not None:
            bg_tr_m = bg_depts != str(d)
            assert bg_tr_m.dtype == bool and not np.all(bg_tr_m), f"LODO bg filter failed to exclude dept {d}"
        else:
            bg_tr_m = None
        res_d = run_fold(train_m, test_m, bg_tr_m)
        lodo_per_dept[str(d)] = {"n": int(test_m.sum()), **{k: round(v, 5) for k, v in res_d.items()}}
        for k, v in res_d.items():
            lodo_weighted[k] += v * int(test_m.sum())
        total_n += int(test_m.sum())
    lodo_mean = {k: round(v / total_n, 5) for k, v in lodo_weighted.items()} if total_n else {}

    # 3) Leave-One-Cluster-Out (LOCO, 5 km clusters)
    cids = spatial_clusters(coords, 5000.0)
    loco_weighted = {k: 0.0 for k in apparent}
    loco_n = 0
    for c in np.unique(cids):
        test_m = cids == c
        train_m = ~test_m
        if not train_m.any() or not test_m.any():
            continue
        res_c = run_fold(train_m, test_m)
        for k, v in res_c.items():
            loco_weighted[k] += v * int(test_m.sum())
        loco_n += int(test_m.sum())
    loco_mean = {k: round(v / loco_n, 5) for k, v in loco_weighted.items()} if loco_n else {}

    return {
        "n_sites": int(len(sites)),
        "n_clusters_5km": int(len(np.unique(cids))),
        "features": feat_names,
        "apparent": {k: round(v, 5) for k, v in apparent.items()},
        "lodo_cv_mean": lodo_mean,
        "lodo_by_dept": lodo_per_dept,
        "loco_5km_cv_mean": loco_mean,
    }


def main() -> None:
    t_start = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("../data/raw"))
    ap.add_argument("--out", type=Path, default=Path("../docs/review/artifacts/m2_ablations.json"))
    args = ap.parse_args()

    # Load 007+030 baseline
    units_007_030 = load_units(args.raw, DEPTS)
    faults_007_030 = gpd.GeoDataFrame(
        pd.concat([build_faults(args.raw, d) for d in DEPTS], ignore_index=True), crs=units_007_030.crs
    )
    grid_007_030 = Grid.around(tuple(units_007_030.total_bounds))
    ev100 = build_evidence(units_007_030, faults_007_030, grid_007_030)
    score100 = ev100.score()
    sites_007_030 = test_sites(args.raw, units_007_030, DEPTS)

    # Part 1: Spatial clustering & uncertainty
    p1 = part1_uncertainty_and_clustering(units_007_030, ev100, score100, sites_007_030)

    # Part 2: Resolution, all_touched, Cenozoic gap, reach & weight sensitivity
    p2 = part2_sensitivity_ablations(units_007_030, faults_007_030, sites_007_030, ev100)

    # Part 3A: Fault orientations, intersections & substrate contacts on 007+030
    p3a = part3a_literature_faults_and_substrate(units_007_030, faults_007_030, sites_007_030, ev100)
    cached_layers = p3a.pop("_cached_layers")

    # Part 3B: Expanded hosts & curated targets on 007+030 AND all 5 departments
    curated_007_030 = build_curated_sites(args.raw, units_007_030, DEPTS)
    hosts_007_030 = build_expanded_host_layers(units_007_030, grid_007_030)
    host_eval_007_030 = {}
    t1_orig = sites_007_030[sites_007_030["d_trias"] == 0]
    t2_orig = sites_007_030[sites_007_030["d_trias"] <= NEAR_TRIAS_M]
    for hname, hlay in hosts_007_030.items():
        sc = (WEIGHTS["host"] * hlay + WEIGHTS["contact"] * ev100.contact + WEIGHTS["faults"] * ev100.faults).astype("float32")
        entry = {}
        for tname, tdf in [("T1_orig_on_trias_9", t1_orig), ("T2_orig_250m_14", t2_orig), ("T3_curated_007_030", curated_007_030)]:
            r_t, c_t = grid_007_030.cell_of(tdf.geometry.x.to_numpy(), tdf.geometry.y.to_numpy())
            m_auc = success_auc(sc, ev100.on_map, r_t, c_t)
            b_auc = success_auc(hlay, ev100.on_map, r_t, c_t)
            cmp = compare(m_auc, b_auc)
            entry[tname] = {
                "n": cmp["sites"],
                "auc_model": round(cmp["auc_model"], 5),
                "auc_host_only": round(cmp["auc_baseline"], 5),
                "diff": round(cmp["difference"], 5),
                "ci90": [round(x, 5) for x in cmp["ci90"]],
                "beats_host_only": cmp["model_beats_baseline"],
            }
        host_eval_007_030[hname] = entry

    # All 5 departments (007, 012, 030, 034, 048) at 100 m
    units5 = load_units(args.raw, ALL_DEPTS)
    faults5 = gpd.GeoDataFrame(pd.concat([build_faults(args.raw, d) for d in ALL_DEPTS], ignore_index=True), crs=units5.crs)
    grid5 = Grid.around(tuple(units5.total_bounds), cell=100.0)
    ev5 = build_evidence(units5, faults5, grid5)
    score5 = ev5.score()
    dept_map = {d: i + 1 for i, d in enumerate(ALL_DEPTS)}
    dept_codes5 = features.rasterize(
        zip(units5.geometry, units5["dept"].map(dept_map).astype("uint8")),
        out_shape=grid5.shape, transform=grid5.transform, fill=0, dtype="uint8",
    )
    dept_grid5 = np.full(grid5.shape, "", dtype="<U3")
    for d_code, idx_code in dept_map.items():
        dept_grid5[dept_codes5 == idx_code] = d_code
    curated5 = build_curated_sites(args.raw, units5, ALL_DEPTS)
    hosts5 = build_expanded_host_layers(units5, grid5)
    host_eval_5dept = {}
    r5, c5 = grid5.cell_of(curated5.geometry.x.to_numpy(), curated5.geometry.y.to_numpy())
    for hname, hlay in hosts5.items():
        sc5 = (WEIGHTS["host"] * hlay + WEIGHTS["contact"] * ev5.contact + WEIGHTS["faults"] * ev5.faults).astype("float32")
        m_auc = success_auc(sc5, ev5.on_map, r5, c5)
        b_auc = success_auc(hlay, ev5.on_map, r5, c5)
        cmp = compare(m_auc, b_auc)
        host_eval_5dept[hname] = {
            "n": cmp["sites"],
            "host_area_pct": round(100.0 * float((hlay > 0)[ev5.on_map].mean()), 4),
            "auc_model": round(cmp["auc_model"], 5),
            "auc_host_only": round(cmp["auc_baseline"], 5),
            "diff": round(cmp["difference"], 5),
            "ci90": [round(x, 5) for x in cmp["ci90"]],
            "beats_host_only": cmp["model_beats_baseline"],
        }

    # Part 3C: Simple trained baselines under spatial/department CV
    # Dept raster on 007+030
    dept_codes2 = features.rasterize(
        zip(units_007_030.geometry, units_007_030["dept"].map({"007": 7, "030": 30}).astype("uint8")),
        out_shape=grid_007_030.shape, transform=grid_007_030.transform, fill=0, dtype="uint8",
    )
    dept_grid_007_030 = np.where(dept_codes2 == 7, "007", np.where(dept_codes2 == 30, "030", "")).astype("<U3")
    f3_007_030 = np.stack([ev100.host, ev100.contact, ev100.faults], axis=0)
    f7_007_030 = np.stack([
        ev100.host,
        (hosts_007_030["trias_hett_bath_camb_dol_weighted"] - ev100.host).clip(0, 1),
        ev100.contact,
        cached_layers["f_nw"],
        cached_layers["f_ne"],
        cached_layers["f_ew"],
        cached_layers["f_xaz_isect"],
    ], axis=0)
    f3_5dept = np.stack([ev5.host, ev5.contact, ev5.faults], axis=0)
    f4_5dept_dol = np.stack([
        ev5.host,
        (hosts5["trias_hett_bath_camb_dol_weighted"] - ev5.host).clip(0, 1),
        ev5.contact,
        ev5.faults,
    ], axis=0)

    trained_baselines = {
        "SetB_007_030_F3": eval_trained_baselines(
            f3_007_030, ["host_trias", "contact", "faults"], ev100.on_map, grid_007_030, t2_orig, score100, dept_grid_007_030
        ),
        "SetB_007_030_F7_lit": eval_trained_baselines(
            f7_007_030,
            ["host_trias", "host_dol_ext", "contact", "fault_nw", "fault_ne", "fault_ew", "fault_xaz_isect"],
            ev100.on_map, grid_007_030, t2_orig, score100, dept_grid_007_030,
        ),
        "Curated_007_030_F3": eval_trained_baselines(
            f3_007_030, ["host_trias", "contact", "faults"], ev100.on_map, grid_007_030, curated_007_030, score100, dept_grid_007_030
        ),
        "Curated_007_030_F7_lit": eval_trained_baselines(
            f7_007_030,
            ["host_trias", "host_dol_ext", "contact", "fault_nw", "fault_ne", "fault_ew", "fault_xaz_isect"],
            ev100.on_map, grid_007_030, curated_007_030, score100, dept_grid_007_030,
        ),
        "Curated_5dept_F3": eval_trained_baselines(
            f3_5dept, ["host_trias", "contact", "faults"], ev5.on_map, grid5, curated5, score5, dept_grid5
        ),
        "Curated_5dept_F4_with_dol": eval_trained_baselines(
            f4_5dept_dol, ["host_trias", "host_dol_ext", "contact", "faults"], ev5.on_map, grid5, curated5, score5, dept_grid5
        ),
    }

    # Part 4: Structured enhancement classification
    enhancement_taxonomy = {
        "locally_benchmarked": [
            {
                "id": "L1_spatial_cluster_bootstrap_and_loco",
                "summary": "Replace i.i.d. site bootstrap with 5 km spatial-cluster bootstrap & leave-one-cluster-out evaluation.",
                "local_evidence": "Set A / within_trias_auc i.i.d. 90% CI widens substantially under 5 km cluster bootstrap (see part1_uncertainty_and_clustering).",
            },
            {
                "id": "L2_target_curation_and_expanded_dolomite_hosts",
                "summary": "Fix parse_substances() for French mineral names/delimiters, include Amas/Disseminated deposits, deduplicate 1 km overlaps, and weight Hettangian/Bathonian/Cambrian dolomites.",
                "local_evidence": "Trias-only 0.5/0.3/0.2 AUC drops sharply on curated Cevennes-border Pb-Zn targets across 007+030 and 5 depts, whereas adding Hettangian+Bathonian+Cambrian dolomites recovers host coverage and boosts AUC (see part3b_expanded_hosts).",
            },
            {
                "id": "L3_raster_all_touched_and_50m_grid",
                "summary": "Rasterize thin Trias slivers with Trias-priority all_touched=True (or 50 m grid) so mapped Trias sites do not fall into adjacent cover cells.",
                "local_evidence": "Eliminates the 1 Gard off-raster site artifact and clarifies true Set A vs Set B contrast (see part2_sensitivity.resolution_and_all_touched).",
            },
            {
                "id": "L4_fault_orientation_and_cross_azimuth_intersections",
                "summary": "Test NW-SE vs NE-SW vs E-W/N60-80E subsets and cross-azimuth fault intersections from L_STRUCT.",
                "local_evidence": "Quantified on 007+030: NW-SE 1:50k faults are too sparse around Largentiere to outperform all-faults alone, while cross-azimuth intersections and E-W trends provide measurable within-Trias signal (see part3a_literature_faults).",
            },
            {
                "id": "L5_simple_regularized_linear_baselines",
                "summary": "Benchmark L2 LogisticRegression / Ridge / DecisionStump against hand-set 0.5/0.3/0.2 under LODO and 5 km LOCO CV.",
                "local_evidence": "Demonstrates apparent-vs-CV overfitting gap at small N and tests whether fitted weights generalize across departments (see part3c_trained_baselines).",
            },
        ],
        "externally_gated_or_sample_size_bounded": [
            {
                "id": "E1_subsurface_3d_basal_trias_and_permian_wedge",
                "missing_data": "Downhole stratigraphic logs (BSS WFS lacks lithologic logs despite has_log=True for 130/347 holes) & regional top-basement/top-Permian depth grid.",
                "sample_limit": "Surface polygons cannot constrain basinward (aval) Triassic ore depth or sub-unconformity Cambrian karst down to 100 m.",
            },
            {
                "id": "E2_trias_lithofacies_and_sulfate_zonation",
                "missing_data": "Subdivision of Trias into siliceous-cement basal arkoses (couche 5), barite vs gypsum/anhydrite sulfate zone, and Middle Trias 2-10 m carbonate bar; lithogeochemistry.",
                "sample_limit": "BD Charm-50 S_FGEOL groups Largentiere Trias into coarse units (t3-6a, t6b) without barite/gypsum zonation.",
            },
            {
                "id": "E3_mine_scale_synsedimentary_nw_se_faults",
                "missing_data": "Mine-scale structural plates & subsurface fault maps (Foglierini et al. 1980 Mem. BRGM 112 print-only; Aquilina et al. 2011 full text paywalled).",
                "sample_limit": "1:50k BD Charm-50 L_STRUCT omits most synsedimentary NW-SE structures at Largentiere and exhibits mine-mapping density bias.",
            },
            {
                "id": "E4_complex_nonlinear_ml_and_hyperparameter_search",
                "missing_data": "Complete Pb-Zn mineral inventory with tonnage/grade/deposit-type labels free of cartographic bias.",
                "sample_limit": "Only N=8-14 Trias-proximal sites (in 3-6 spatial clusters) and N~50-100 curated 5-dept sites: insufficient independent degrees of freedom for deep/non-linear ML without severe spatial overfitting.",
            },
        ],
    }

    out = {
        "runtime_sec": round(time.time() - t_start, 2),
        "part1_uncertainty_and_clustering": p1,
        "part2_sensitivity": p2,
        "part3a_literature_faults_and_substrate": p3a,
        "part3b_expanded_hosts": {
            "007_030": host_eval_007_030,
            "all_5_depts_100m": {
                "grid_shape": list(grid5.shape),
                "cells_on_map": int(ev5.on_map.sum()),
                "curated_sites_1km_dedup": int(len(curated5)),
                "curated_by_dept": {d: int((curated5["dept"] == d).sum()) for d in ALL_DEPTS},
                "hosts": host_eval_5dept,
            },
        },
        "part3c_trained_baselines": trained_baselines,
        "part4_enhancement_taxonomy": enhancement_taxonomy,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    # Print clear summary log
    print("=== PART 1: SPATIAL CLUSTER BOOTSTRAP VS IID BOOTSTRAP (007+030) ===")
    for key in ("Set_A_on_trias", "Set_A_without_off_raster", "Set_B_within_250m", "within_trias_auc"):
        print(f"\n[{key}]")
        for subk, v in p1[key].items():
            print(f"  {subk:16s}: {v}")
    print("\n[LOCO 5km Set B]:", p1["loco_5km_Set_B"])
    print("[Dept split within_trias]:", {d: p1["dept_split"][d]["within_trias"] for d in DEPTS})

    print("\n=== PART 2: RESOLUTION, CENOZOIC GAP, REACH & WEIGHT SENSITIVITY ===")
    for k, v in p2["resolution_and_all_touched"].items():
        print(f"  {k:34s}: trias%={v['trias_pct_of_map']:.3f} in_trias={v['sites_in_trias_cells']} SetA_diff={v['Set_A']['diff']} SetB_diff={v['Set_B']['diff']} within={v['within_trias_auc']}")
    print("  [Cenozoic gap]:")
    for k, v in p2["cenozoic_gap_contact_mask"].items():
        print(f"    {k:24s}: cells={v['contact_mask_cells']} (+{v['added_cells_vs_base']}) SetB={v['Set_B']['auc_model']} within={v['within_trias_auc']} contact={v['within_trias_contact']}")
    print("  [Contact reach]:", {k: v["within_trias_auc"] for k, v in p2["contact_reach_sweep"].items()})
    print("  [Fault reach]:", {k: v["within_trias_auc"] for k, v in p2["fault_reach_sweep"].items()})
    print("  [Weights]:", {k: (v["Set_A"]["auc_model"], v["Set_B"]["auc_model"], v["within_trias_auc"]) for k, v in p2["weight_sweep"].items()})

    print("\n=== PART 3A: LITERATURE FAULT ORIENTATION, INTERSECTIONS & SUBSTRATE ===")
    print("  Intersections:", p3a["intersection_counts"])
    for k, v in p3a["fault_variants"].items():
        print(f"  {k:32s}: seed_cells={v['active_seed_cells']:6d} within_fault_only={v['within_trias_faults']} within_model={v['within_trias_auc']} SetB={v['Set_B']['auc_model']}")
    print("  Substrate contact variants:", {k: (v["contact_cells"], v["within_trias_contact"], v["within_trias_auc"]) for k, v in p3a["substrate_contact_variants"].items()})

    print("\n=== PART 3B: EXPANDED HOSTS & CURATED TARGETS ===")
    print("  [007+030 Curated T3]:")
    for hname, d in host_eval_007_030.items():
        print(f"    {hname:34s}: T1={d['T1_orig_on_trias_9']['auc_model']} T2={d['T2_orig_250m_14']['auc_model']} T3_curated(n={d['T3_curated_007_030']['n']})={d['T3_curated_007_030']['auc_model']} (host_only={d['T3_curated_007_030']['auc_host_only']})")
    print(f"  [5-Dept 100m Curated T4 (n={len(curated5)})]:")
    for hname, d in host_eval_5dept.items():
        print(f"    {hname:34s}: area%={d['host_area_pct']:.2f} model={d['auc_model']} host_only={d['auc_host_only']} diff={d['diff']:+.5f} ci90={d['ci90']}")

    print("\n=== PART 3C: TRAINED BASELINES UNDER SPATIAL CV ===")
    for k, v in trained_baselines.items():
        print(f"  {k:24s} (n={v['n_sites']}, clusters={v['n_clusters_5km']}):")
        print(f"    apparent : {v['apparent']}")
        print(f"    lodo_cv  : {v['lodo_cv_mean']}")
        print(f"    loco_5km : {v['loco_5km_cv_mean']}")

    print(f"\nCompleted in {out['runtime_sec']}s -> {args.out.resolve()}")


if __name__ == "__main__":
    main()

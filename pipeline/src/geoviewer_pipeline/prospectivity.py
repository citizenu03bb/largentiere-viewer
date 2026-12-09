"""Expert-weighted favourability for Largentière-type Pb-Zn, and its test.

The weights are fixed in advance and written down with their sources
(career-strategy doc 55, "Modèle à dire d'expert"); nothing here is fitted to
the deposits. Every known deposit is therefore test data.

Grid: 100 m cells in Lambert-93 over the Ardèche (07) and Gard (30) maps.
Evidence layers, each a 0-1 membership:
  H  host rock: 1 on Triassic units, else 0
  C  basement-cover contact: 1 - d / 3 km, floored at 0
  F  faults (all directions): 1 - d / 1 km, floored at 0
Score = 0.5 H + 0.3 C + 0.2 F. Baseline to beat: H alone.

Usage: uv run prospectivity [--raw ../data/raw] [--out ../data/derived] [--web ../web/public/data]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import box
from rasterio import features
from rasterio.transform import from_origin
from rasterio.warp import Resampling, calculate_default_transform, reproject
from scipy import ndimage

from .boreholes import DISTRICT_BBOX
from .build import LICENCE, ROOT, build_faults, build_geology, build_mineral_sites, layer_path

DEPTS = ("007", "030")
CELL_M = 100.0
WEIGHTS = {"host": 0.5, "contact": 0.3, "faults": 0.2}
CONTACT_REACH_M = 3000.0
FAULT_REACH_M = 1000.0
NEAR_TRIAS_M = 250.0
CLUSTER_M = 5000.0  # deposits closer than this (single linkage) are not independent tests
SOURCE = "Derived from BRGM BD Charm-50 (Ardèche 007, Gard 030): geology, faults and mineral sites"

# Classes from the legend description: notations are ambiguous (`M` is both
# migmatite and Quaternary beach ridges), the descriptions are not.
TRIAS = re.compile(r"trias|keuper|muschelkalk|buntsandstein|norien|carnien|ladinien|anisien", re.I)
TRIAS_NOTATION = re.compile(r"^t(\d|-)")
MESOZOIC_NOTATION = re.compile(r"^[ljnc]\d")  # Lias, Jurassic, Cretaceous (e.g. j6sD, a dolomite with no stage named)
MESOZOIC = re.compile(
    r"rhétien|lias|hettang|sinémur|pliensbach|domérien|carixien|toarc|aalén|bajoc|bathon|callov|oxford|"
    r"kimm|tithon|portland|jurassique|dogger|malm|berrias|valangin|hauteriv|barrém|aptien|albien|"
    r"bédoulien|gargasien|urgonien|cénoman|turon|conia|santon|campan|maastricht|crétacé",
    re.I,
)
CENOZOIC = re.compile(
    r"quaternaire|holocène|pléistocène|pleistocène|actuel|récent|alluvion|colluvion|éboulis|villafranch|"
    r"pliocène|miocène|oligocène|éocène|paléocène|tertiaire|cénozoïque|basalt|volcan|hydrographie",
    re.I,
)
BASEMENT = re.compile(
    r"gneiss|granit|migmatit|anatexit|nébulit|agmatit|micaschist|leptynit|amphibolit|cambr|ordovic|silur|"
    r"dévon|carbonif|stéphan|westphal|permien|autunien|saxonien|houill|vaugnérit|diorit|cornéenne|mylonit|"
    r"série cévenole|série ardéchoise|schistes des cévennes|paléozo|rhyolit|aplite|pegmatit|quartzite|schiste",
    re.I,
)
CLASS_CODES = {"basement": 1, "cover": 2, "trias": 3}  # 0 = other (Cenozoic, volcanic, water), 255 = off map


def rock_class(description: str | None, notation: str | None) -> str | None:
    """Trias, other Mesozoic cover, pre-Triassic basement, or None (younger or unknown)."""
    d = description or ""
    if TRIAS.search(d) or TRIAS_NOTATION.match(notation or ""):
        return "trias"
    if MESOZOIC.search(d) or MESOZOIC_NOTATION.match(notation or ""):
        return "cover"
    if CENOZOIC.search(d):
        return None
    if BASEMENT.search(d):
        return "basement"
    return None


@dataclass(frozen=True)
class Grid:
    x0: float  # west edge
    y0: float  # north edge
    nx: int
    ny: int
    cell: float = CELL_M

    @classmethod
    def around(cls, bounds: tuple[float, float, float, float], cell: float = CELL_M) -> Grid:
        minx, miny, maxx, maxy = bounds
        x0, y1 = np.floor(minx / cell) * cell, np.ceil(maxy / cell) * cell
        return cls(x0, y1, int(np.ceil((maxx - x0) / cell)), int(np.ceil((y1 - miny) / cell)), cell)

    @property
    def transform(self):
        return from_origin(self.x0, self.y0, self.cell, self.cell)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)

    def cell_of(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        col = np.floor((np.asarray(x) - self.x0) / self.cell).astype(int)
        row = np.floor((self.y0 - np.asarray(y)) / self.cell).astype(int)
        return row, col


def load_units(raw: Path, depts=DEPTS) -> gpd.GeoDataFrame:
    parts = []
    for dept in depts:
        g = gpd.read_file(layer_path(raw, dept, "S_FGEOL"))[["NOTATION", "DESCR", "geometry"]]
        parts.append(g.assign(dept=dept))
    g = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs)
    g["rock"] = [rock_class(d, n) for d, n in zip(g["DESCR"], g["NOTATION"])]
    return g


def rasterize_classes(units: gpd.GeoDataFrame, grid: Grid) -> np.ndarray:
    codes = units["rock"].map(CLASS_CODES).fillna(0).astype(int)
    return features.rasterize(
        zip(units.geometry, codes), out_shape=grid.shape, transform=grid.transform, fill=255, dtype="uint8"
    )


def distance_to(mask: np.ndarray, cell: float) -> np.ndarray:
    """Distance in metres from every cell to the nearest True cell (inf if none)."""
    if not mask.any():
        return np.full(mask.shape, np.inf, dtype="float32")
    return (ndimage.distance_transform_edt(~mask) * cell).astype("float32")


def contact_mask(classes: np.ndarray) -> np.ndarray:
    """Basement cells that touch Mesozoic cover (Trias or younger Mesozoic)."""
    cover = (classes == CLASS_CODES["trias"]) | (classes == CLASS_CODES["cover"])
    return (classes == CLASS_CODES["basement"]) & ndimage.binary_dilation(cover, structure=np.ones((3, 3), bool))


def linear_decay(distance: np.ndarray, reach: float) -> np.ndarray:
    return np.clip(1.0 - distance / reach, 0.0, 1.0).astype("float32")


@dataclass
class Evidence:
    grid: Grid
    on_map: np.ndarray
    host: np.ndarray
    contact: np.ndarray
    faults: np.ndarray

    def score(self, weights: dict[str, float] = WEIGHTS) -> np.ndarray:
        return (weights["host"] * self.host + weights["contact"] * self.contact + weights["faults"] * self.faults).astype(
            "float32"
        )


def build_evidence(units: gpd.GeoDataFrame, faults: gpd.GeoDataFrame, grid: Grid) -> Evidence:
    classes = rasterize_classes(units, grid)
    fault_cells = features.rasterize(
        ((geom, 1) for geom in faults.geometry), out_shape=grid.shape, transform=grid.transform, fill=0, all_touched=True, dtype="uint8"
    ).astype(bool)
    return Evidence(
        grid=grid,
        on_map=classes != 255,
        host=(classes == CLASS_CODES["trias"]).astype("float32"),
        contact=linear_decay(distance_to(contact_mask(classes), grid.cell), CONTACT_REACH_M),
        faults=linear_decay(distance_to(fault_cells, grid.cell), FAULT_REACH_M),
    )


def test_sites(raw: Path, units: gpd.GeoDataFrame, depts=DEPTS) -> gpd.GeoDataFrame:
    """Pb/Zn stratiform deposits and occurrences, with their distance to the Trias.

    Veins, stockworks and mine workings are left out: they are a different deposit type.
    """
    sites = pd.concat([build_mineral_sites(raw, d).assign(dept=d) for d in depts], ignore_index=True)
    sites = gpd.GeoDataFrame(sites, crs=units.crs)
    sites = sites[sites["substances"].str.contains(r"\b(?:Pb|Zn)\b", regex=True) & sites["kind"].isin(["stratiform", "occurrence"])]
    trias = units[units["rock"] == "trias"].geometry.union_all()
    sites = sites.assign(d_trias=sites.geometry.distance(trias))
    return sites.reset_index(drop=True)


def success_auc(score: np.ndarray, on_map: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Per site: the share of map area ranked below the site's cell, ties counted half.

    The mean over sites is the area under the success-rate curve (0.5 = no better than chance).
    """
    area = np.sort(score[on_map])
    s = score[rows, cols]
    below = np.searchsorted(area, s, side="left")
    tied = np.searchsorted(area, s, side="right") - below
    return (below + 0.5 * tied) / area.size


def compare(per_site_model: np.ndarray, per_site_base: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = per_site_model.size
    idx = rng.integers(0, n, size=(n_boot, n))
    diff = per_site_model[idx].mean(1) - per_site_base[idx].mean(1)
    lo, hi = np.quantile(diff, [0.05, 0.95])
    return {
        "sites": int(n),
        "auc_model": float(per_site_model.mean()),
        "auc_baseline": float(per_site_base.mean()),
        "difference": float(per_site_model.mean() - per_site_base.mean()),
        "ci90": [float(lo), float(hi)],
        "model_beats_baseline": bool(lo > 0),
    }


def spatial_clusters(xy: np.ndarray, radius: float = CLUSTER_M) -> np.ndarray:
    """Cluster id per point: points linked by steps of at most `radius` (single linkage),
    numbered in order of first appearance."""
    labels = np.full(len(xy), -1, dtype=int)
    next_id = 0
    for i in range(len(xy)):
        if labels[i] != -1:
            continue
        labels[i] = next_id
        queue = deque([i])
        while queue:
            u = queue.popleft()
            near = np.hypot(xy[:, 0] - xy[u, 0], xy[:, 1] - xy[u, 1]) <= radius
            for v in np.flatnonzero(near & (labels == -1)):
                labels[v] = next_id
                queue.append(int(v))
        next_id += 1
    return labels


def cluster_compare(
    per_site_model: np.ndarray, per_site_base: np.ndarray, clusters: np.ndarray, n_boot: int = 10000, seed: int = 0
) -> dict:
    """`compare` with whole spatial clusters resampled instead of sites, and the
    difference with each cluster left out in turn (leave-one-cluster-out)."""
    ids = np.unique(clusters)
    model_parts = [per_site_model[clusters == c] for c in ids]
    base_parts = [per_site_base[clusters == c] for c in ids]
    rng = np.random.default_rng(seed)
    diff, model_mean = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        draw = rng.integers(0, ids.size, size=ids.size)
        m = np.concatenate([model_parts[j] for j in draw])
        model_mean[b], diff[b] = m.mean(), m.mean() - np.concatenate([base_parts[j] for j in draw]).mean()
    lo, hi = np.quantile(diff, [0.05, 0.95])
    loco = [
        float(per_site_model[clusters != c].mean() - per_site_base[clusters != c].mean()) for c in ids if (clusters != c).any()
    ]
    return {
        "clusters": int(ids.size),
        "cluster_sizes": [int((clusters == c).sum()) for c in ids],
        "ci90": [float(lo), float(hi)],
        "p_difference_le_0": float((diff <= 0).mean()),
        "model_beats_baseline": bool(lo > 0),
        "model_ci90": [float(q) for q in np.quantile(model_mean, [0.05, 0.95])],
        "leave_one_cluster_out_difference": [min(loco), max(loco)] if loco else None,
    }


# Web layer: classes by share of map area ranked at or above the cell, as in the
# success-rate test. Cells below the last class stay transparent.
WEB_CLASSES = [
    (0.01, "Top 1% of the map", (165, 0, 38)),
    (0.03, "Top 1–3%", (227, 74, 51)),
    (0.10, "Top 3–10%", (252, 141, 89)),
]  # a top 10–25% class was dropped: it shaded nearly every cell within 100 m of a fault
WEB_ALPHA = 215
WEB_DEPT = "007"  # the app shows the Ardèche map; the score itself uses both departments
FORMATION_MIN_CELLS = 20  # 0.2 km²: smaller slivers make noisy shares


def class_thresholds(score: np.ndarray, on_map: np.ndarray) -> list[float]:
    """Score that starts each class: the quantile of the map's scores at 1 - top."""
    values = score[on_map]
    return [float(np.quantile(values, 1 - top)) for top, _, _ in WEB_CLASSES]


def evidence_score(evidence: np.ndarray, weights: dict[str, float] = WEIGHTS) -> np.ndarray:
    """Score of each pixel of a packed evidence image, as the app computes it
    (web/src/favourability.ts cellAt, ask favourability.py cell_at): same 8-bit
    memberships, same operations in the same order, in float64 like JavaScript."""
    r, g, b = (evidence[..., i].astype(np.float64) for i in range(3))
    return weights["host"] * (r == 255) + weights["contact"] * (g / 255) + weights["faults"] * (b / 255)


def class_image(evidence: np.ndarray, thresholds: list[float]) -> np.ndarray:
    """RGBA image of the area classes, painted from the packed evidence image itself,
    so every pixel's colour is the class the "why this cell" panel reports for it."""
    score = evidence_score(evidence)
    on = evidence[..., 0] != 0
    rgba = np.zeros(evidence.shape[:2] + (4,), np.uint8)
    # paint from the widest class to the narrowest, so the top classes win
    for threshold, (_, _, color) in reversed(list(zip(thresholds, WEB_CLASSES))):
        cells = on & (score >= threshold) & (score > 0)
        rgba[cells, :3] = color
        rgba[cells, 3] = WEB_ALPHA
    return rgba


def evidence_image(ev: Evidence, show: np.ndarray) -> np.ndarray:
    """Evidence packed for the browser: R = 0 off the map, 128 on it, 255 on the Trias;
    G = contact membership, B = fault membership (0-255). Alpha is always 255, so the
    browser cannot alter the colour channels when it decodes the image."""
    rgba = np.zeros(ev.host.shape + (4,), np.uint8)
    rgba[..., 0] = np.where(show, np.where(ev.host == 1, 255, 128), 0)
    rgba[..., 1] = np.where(show, np.round(ev.contact * 255), 0)
    rgba[..., 2] = np.where(show, np.round(ev.faults * 255), 0)
    rgba[..., 3] = 255
    return rgba


def to_web_mercator(images: dict[str, np.ndarray], grid: Grid, bounds: tuple[float, float, float, float]):
    """Reproject Lambert-93 RGBA images to EPSG:3857 over `bounds` (Lambert-93), nearest neighbour.

    Returns the images and their [west, south, east, north] bounds in degrees, which
    deck.gl's BitmapLayer maps linearly in Web Mercator.
    """
    minx, miny, maxx, maxy = bounds
    col0, row0 = int((minx - grid.x0) // grid.cell), int((grid.y0 - maxy) // grid.cell)
    col1, row1 = int(np.ceil((maxx - grid.x0) / grid.cell)), int(np.ceil((grid.y0 - miny) / grid.cell))
    src_transform = from_origin(grid.x0 + col0 * grid.cell, grid.y0 - row0 * grid.cell, grid.cell, grid.cell)
    w, h = col1 - col0, row1 - row0
    left, top = grid.x0 + col0 * grid.cell, grid.y0 - row0 * grid.cell
    dst_transform, dw, dh = calculate_default_transform(2154, 3857, w, h, left, top - h * grid.cell, left + w * grid.cell, top)
    out = {}
    for name, img in images.items():
        dst = np.zeros((4, dh, dw), np.uint8)
        reproject(
            np.moveaxis(img[row0:row1, col0:col1], -1, 0), dst, src_transform=src_transform, src_crs=2154,
            dst_transform=dst_transform, dst_crs=3857, resampling=Resampling.nearest,
        )
        out[name] = dst
    west, north = dst_transform @ (0, 0)
    east, south = dst_transform @ (dw, dh)
    lon = lambda x: float(np.degrees(x / 6378137.0))
    lat = lambda y: float(np.degrees(2 * np.arctan(np.exp(y / 6378137.0)) - np.pi / 2))
    return out, [lon(west), lat(south), lon(east), lat(north)]


def write_png(path: Path, bands: np.ndarray) -> None:
    with rasterio.Env(GDAL_PAM_ENABLED="NO"):
        with rasterio.open(path, "w", driver="PNG", width=bands.shape[2], height=bands.shape[1], count=4, dtype="uint8") as dst:
            dst.write(bands)


def formation_stats(score: np.ndarray, codes: np.ndarray, area: np.ndarray, thresholds: list[float]) -> list[dict]:
    """Per legend code inside `area`: mean score and the share of its cells in each top class."""
    rows = []
    for code in np.unique(codes[area & (codes > 0)]):
        cells = area & (codes == code)
        n = int(cells.sum())
        if n < FORMATION_MIN_CELLS:
            continue
        s = score[cells]
        row = {"legend_code": int(code), "km2": round(n * 0.01, 2), "mean_score": round(float(s.mean()), 3)}
        for (top, _, _), t in zip(WEB_CLASSES, thresholds):
            row[f"share_top{round(top * 100)}"] = round(float((s >= t).mean()), 3)
        rows.append(row)
    return sorted(rows, key=lambda r: (-r["share_top3"], -r["mean_score"]))


def district_mask(grid: Grid) -> np.ndarray:
    lat0, lon0, lat1, lon1 = DISTRICT_BBOX
    box_l93 = gpd.GeoSeries([box(lon0, lat0, lon1, lat1)], crs=4326).to_crs(2154)
    return features.rasterize(((g, 1) for g in box_l93), out_shape=grid.shape, transform=grid.transform, fill=0, dtype="uint8").astype(bool)


def export_web(
    ev: Evidence, score: np.ndarray, units: gpd.GeoDataFrame, report: dict, web: Path, legend_codes: np.ndarray | None = None
) -> dict:
    dept_units = units[units["dept"] == WEB_DEPT]
    show = features.rasterize(
        ((g, 1) for g in dept_units.geometry), out_shape=ev.grid.shape, transform=ev.grid.transform, fill=0, dtype="uint8"
    ).astype(bool)
    thresholds = class_thresholds(score, ev.on_map)
    images, bounds = to_web_mercator({"evidence": evidence_image(ev, show)}, ev.grid, tuple(dept_units.total_bounds))
    # The colour image is drawn from the reprojected evidence, pixel for pixel.
    images["favourability"] = np.moveaxis(class_image(np.moveaxis(images["evidence"], 0, -1), thresholds), -1, 0)
    web.mkdir(parents=True, exist_ok=True)
    for name, bands in images.items():
        write_png(web / f"{name}.png", bands)
    levels = np.linspace(0, 1, 1001)
    meta = {
        "source": SOURCE,
        "licence": LICENCE,
        "bounds": bounds,
        "weights": WEIGHTS,
        "contact_reach_m": CONTACT_REACH_M,
        "fault_reach_m": FAULT_REACH_M,
        "classes": [
            {"top": top, "label": label, "color": list(color), "min_score": t}
            for (top, label, color), t in zip(WEB_CLASSES, thresholds)
        ],
        # score at each 0.1% of map area (Ardèche + Gard), to tell a clicked cell's rank
        "score_quantiles": [round(float(q), 5) for q in np.quantile(score[ev.on_map], levels)],
        "test": {
            # Set A: deposits on a Trias polygon. The within-Trias AUC is computed on those whose
            # 100 m cell is Trias too (one Gard deposit sits on a sliver too thin to fill a cell).
            "sites_on_trias": report["tests"]["A_on_trias"]["sites"],
            "sites_in_trias_cells": report["post_hoc"]["sites_in_trias_cells"],
            "within_trias_auc": round(report["post_hoc"]["within_trias_auc"]["model"], 2),
            "within_trias_auc_ci90": [round(x, 2) for x in report["post_hoc"]["within_trias_auc_model_ci90"]],
            # the same interval when deposits within 5 km of each other are resampled together
            "within_trias_auc_ci90_clustered": [
                round(x, 2) for x in report["post_hoc"]["clustered_5km"]["within_trias"]["model_ci90"]
            ],
            "within_trias_clusters": report["post_hoc"]["clustered_5km"]["within_trias"]["clusters"],
        },
    }
    if legend_codes is not None:
        # Which formations rank high, for the question service: Largentière district and all of Ardèche.
        meta["formations"] = {
            "district": formation_stats(score, legend_codes, show & district_mask(ev.grid), thresholds),
            "ardeche": formation_stats(score, legend_codes, show, thresholds),
        }
    (web / "favourability.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    return meta


def run(raw: Path, out: Path, web: Path | None = None) -> dict:
    units = load_units(raw)
    faults = pd.concat([build_faults(raw, d) for d in DEPTS], ignore_index=True)
    grid = Grid.around(tuple(units.total_bounds))
    ev = build_evidence(units, gpd.GeoDataFrame(faults, crs=units.crs), grid)
    score = ev.score()
    sites = test_sites(raw, units)
    rows, cols = grid.cell_of(sites.geometry.x.to_numpy(), sites.geometry.y.to_numpy())
    model = success_auc(score, ev.on_map, rows, cols)
    base = success_auc(ev.host, ev.on_map, rows, cols)
    sets = {"A_on_trias": sites["d_trias"] == 0, "B_within_250m": sites["d_trias"] <= NEAR_TRIAS_M}
    # Added after the first run, so not part of the test fixed in advance: how the model ranks the
    # deposits among Trias cells only (0.5 = random), what each layer does there, and the set A test
    # without the site whose point is on a Trias polygon but whose 100 m cell is not.
    trias = ev.host == 1
    in_trias = trias[rows, cols]
    a_mask = sets["A_on_trias"].to_numpy()
    within = {"model": success_auc(score, trias, rows[in_trias], cols[in_trias])}
    for layer in ("contact", "faults"):
        within[layer] = success_auc(getattr(ev, layer), trias, rows[in_trias], cols[in_trias])
    rng = np.random.default_rng(0)
    boot = rng.choice(within["model"], size=(10000, within["model"].size)).mean(1)
    post_hoc = {
        "sites_in_trias_cells": int(in_trias.sum()),
        "within_trias_auc": {k: float(v.mean()) for k, v in within.items()},
        "within_trias_auc_model_ci90": [float(q) for q in np.quantile(boot, [0.05, 0.95])],
        "within_trias_auc_by_dept": {
            d: float(within["model"][(sites["dept"].to_numpy()[in_trias] == d)].mean()) for d in DEPTS
        },
        "A_without_off_raster_sites": compare(model[a_mask & in_trias], base[a_mask & in_trias]),
    }
    # Added with the 2026-12 audit (post hoc): nearby deposits are not independent, so the same
    # tests with 5 km clusters resampled as wholes, and the spread when one cluster is left out.
    xy = np.column_stack([sites.geometry.x.to_numpy(), sites.geometry.y.to_numpy()])
    clustered = {
        name: cluster_compare(model[m], base[m], spatial_clusters(xy[m]))
        for name, m in {
            "A_on_trias": a_mask,
            "B_within_250m": sets["B_within_250m"].to_numpy(),
            "A_without_off_raster_sites": a_mask & in_trias,
        }.items()
    }
    # Within the Trias the baseline is a random cell: 0.5 for every site.
    clustered["within_trias"] = cluster_compare(
        within["model"], np.full_like(within["model"], 0.5), spatial_clusters(xy[in_trias])
    )
    post_hoc["clustered_5km"] = clustered
    off_raster = sites[a_mask & ~in_trias]
    post_hoc["off_raster_sites"] = [
        {"dept": r.dept, "kind": r.kind, "substances": r.substances, "x": round(r.geometry.x, 1), "y": round(r.geometry.y, 1)}
        for r in off_raster.itertuples()
    ]
    report = {
        "source": SOURCE,
        "licence": LICENCE,
        "weights": WEIGHTS,
        "grid": {"cell_m": grid.cell, "shape": list(grid.shape), "cells_on_map": int(ev.on_map.sum())},
        "trias_share_of_map": float(ev.host[ev.on_map].mean()),
        "tests": {name: compare(model[m.to_numpy()], base[m.to_numpy()]) for name, m in sets.items()},
        "post_hoc": post_hoc,
        "sites": [
            {"dept": r.dept, "kind": r.kind, "substances": r.substances, "d_trias_m": round(float(r.d_trias), 1),
             "auc_model": round(float(a), 4), "auc_baseline": round(float(b), 4)}
            for r, a, b in zip(sites.itertuples(), model, base)
            if r.d_trias <= NEAR_TRIAS_M
        ],
    }
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "evidence.npz", host=ev.host, contact=ev.contact, faults=ev.faults, score=score,
                        on_map=ev.on_map, transform=np.array([grid.x0, grid.y0, grid.cell]))
    (out / "prospectivity.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    if web is not None:
        geology, _ = build_geology(raw, WEB_DEPT)
        codes = features.rasterize(
            zip(geology.geometry, geology["legend_code"].astype(int)), out_shape=grid.shape, transform=grid.transform, fill=0, dtype="int32"
        )
        export_web(ev, score, units, report, web, codes)
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    ap.add_argument("--out", type=Path, default=ROOT / "data/derived")
    ap.add_argument("--web", type=Path, default=ROOT / "web/public/data", help="where the app reads its layers")
    args = ap.parse_args(argv)
    report = run(args.raw, args.out, args.web)
    print(json.dumps(report["tests"], indent=2))

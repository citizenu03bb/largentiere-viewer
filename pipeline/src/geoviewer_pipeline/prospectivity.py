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

Usage: uv run prospectivity [--raw ../data/raw] [--out ../data/derived]
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio import features
from rasterio.transform import from_origin
from scipy import ndimage

from .build import ROOT, build_faults, build_mineral_sites, layer_path

DEPTS = ("007", "030")
CELL_M = 100.0
WEIGHTS = {"host": 0.5, "contact": 0.3, "faults": 0.2}
CONTACT_REACH_M = 3000.0
FAULT_REACH_M = 1000.0
NEAR_TRIAS_M = 250.0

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


def run(raw: Path, out: Path) -> dict:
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
    report = {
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
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    ap.add_argument("--out", type=Path, default=ROOT / "data/derived")
    args = ap.parse_args(argv)
    report = run(args.raw, args.out)
    print(json.dumps(report["tests"], indent=2))

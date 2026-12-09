"""Turn the BRGM BD Charm-50 shapefiles for one department into web layers.

Outputs (GeoJSON in WGS84, plus a legend and a metadata file) go to
web/public/data/, where the React app reads them.

Usage: uv run build-layers [--dept 007] [--raw ../data/raw] [--out ../web/public/data]
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import date, datetime
from pathlib import Path

import geopandas as gpd
import shapely

from .ask_index import write_ask_index
from .boreholes import SNAPSHOT as BOREHOLES_SNAPSHOT, build_boreholes

ROOT = Path(__file__).resolve().parents[3]
SOURCE_CRS = 2154  # Lambert-93, the CRS of every BD Charm-50 layer
# 5 decimal places of a degree is about 1 m here, well under the simplification
# tolerance, and makes the gzipped geology about 20% smaller than 6 places.
COORDINATE_DECIMALS = 5
SIMPLIFY_M = {"geology": 15.0, "faults": 10.0, "veins": 5.0}  # ~0.2-0.3 mm at 1:50 000
# Geology is simplified as a coverage (shapely.coverage_simplify), so neighbours keep
# their shared edges: no overlaps, no slivers. Its Visvalingam-Whyatt tolerance is not
# a distance like Douglas-Peucker's: 15 m deviates about as much as 10 m of the old
# per-polygon simplify (95th percentile ~12 m) for about 1.5x the vertices.
# Lines shorter than this, once written, collapse to a point: they are dropped.
MIN_LINE_DEG = 10.0**-COORDINATE_DECIMALS
# A department can reuse a CODE_LEG for different units (012: 282; 034: 85, 111, 112).
# Each extra unit gets CODE_LEG * LEGEND_CODE_STEP + k, so codes stay integers.
LEGEND_CODE_STEP = 1000

MINERAL_SITE_KINDS = {
    "Filon minéralisé": "vein",
    "Filons minéralisés croisés (stockwerk)": "stockwork",
    "Filon à directions multiples": "vein",
    "Gîte stratiforme": "stratiform",
    "Indice ou gîte minéralisé de forme non précisée": "occurrence",
    "Placer (gîte alluvionnaire)": "placer",
    "Exploitation souterraine, ancienne mine, ou cave": "old_mine",
    "Puits de mine": "mine_shaft",
}

# Substance words that appear in the ATTR field, mapped to short labels.
SUBSTANCE_WORDS = {
    "galène": "Pb",
    "argent": "Ag",
    "fluorine": "F",
    "barytine": "Ba",
    "bar": "Ba",
}


def cmyk_to_hex(c: float, m: float, y: float, k: float) -> str | None:
    """Convert BRGM percentage CMYK (0-100, -1 = no fill) to #rrggbb."""
    if min(c, m, y, k) < 0:
        return None
    r = round(255 * (1 - c / 100) * (1 - k / 100))
    g = round(255 * (1 - m / 100) * (1 - k / 100))
    b = round(255 * (1 - y / 100) * (1 - k / 100))
    return f"#{r:02x}{g:02x}{b:02x}"


def parse_substances(attr: object) -> list[str]:
    """Extract element or mineral labels from an ATTR value.

    Values look like "6-4012/bar-Pb", "1-4008/Pb-Zn", "Galène/Argent",
    "Fluorine/Barytine", "4-4007" (index only) or empty.
    """
    if not isinstance(attr, str) or not attr.strip():
        return []
    text = attr.strip()
    if re.match(r"^\d+-\d+", text):
        if "/" not in text:
            return []
        text = text.split("/", 1)[1]
    found: list[str] = []
    for token in re.split(r"[/\-\s]+", text):
        if not token:
            continue
        label = SUBSTANCE_WORDS.get(token.lower())
        if label is None and re.fullmatch(r"[A-Z][a-z]?", token):
            label = token
        if label and label not in found:
            found.append(label)
    return found


def fault_kind(descr: str) -> str | None:
    d = descr.lower()
    if "chevauchement" in d or "inverse" in d:
        return "thrust"
    if "décrochement" in d:
        return "strike_slip"
    if "faille" in d:
        return "fault"
    return None


def fault_certainty(descr: str) -> str:
    d = descr.lower()
    return "inferred" if any(w in d for w in ("supposé", "masqué", "hypothétique")) else "observed"


# BRGM's INSPIRE metadata for both BD Charm-50 and the BSS: open data, no
# conditions on access or use. InfoTerre's terms put its data under Licence
# Ouverte 2.0, which asks for the source and the date of last update.
LICENCE = "Licence Ouverte 2.0 (Etalab); © BRGM"


def file_date(path: Path) -> str:
    """Date of a source file as delivered (unzip keeps BRGM's timestamps)."""
    return datetime.fromtimestamp(path.stat().st_mtime).date().isoformat()


def retrieved_date(geojson: Path) -> str:
    """Date the BSS snapshot was fetched: its own field, else the file's date."""
    return json.loads(geojson.read_text()).get("retrieved") or file_date(geojson)


def layer_path(raw: Path, dept: str, name: str) -> Path:
    return raw / f"GEO050K_HARM_{dept}" / f"GEO050K_HARM_{dept}_{name}_2154.shp"


def unique_legend_codes(g: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Give each (legend_code, notation) its own code; fail if one code then means two things.

    Where a department reuses a code, the notations are sorted: the first keeps the code,
    the k-th gets code * LEGEND_CODE_STEP + k. Departments without reuse are unchanged.
    """
    g = g.copy()
    pairs = g[["legend_code", "notation"]].drop_duplicates().sort_values(["legend_code", "notation"], na_position="first")
    rank = pairs.groupby("legend_code").cumcount()
    new_code = {
        (code, notation): code if k == 0 else code * LEGEND_CODE_STEP + k
        for code, notation, k in zip(pairs["legend_code"], pairs["notation"], rank)
    }
    added = {new for (code, _), new in new_code.items() if new != code}
    if len(set(new_code.values())) != len(new_code) or added & set(pairs["legend_code"]):
        raise ValueError("re-keyed legend codes collide with existing ones")
    g["legend_code"] = [new_code[key] for key in zip(g["legend_code"], g["notation"])]
    meaning = g[["legend_code", "notation", "description", "color"]].drop_duplicates()
    clash = meaning[meaning.duplicated("legend_code", keep=False)]
    if len(clash):
        raise ValueError(f"legend codes with more than one description or colour: {sorted(set(clash['legend_code']))}")
    return g


def build_geology(raw: Path, dept: str) -> tuple[gpd.GeoDataFrame, list[dict]]:
    g = gpd.read_file(layer_path(raw, dept, "S_FGEOL"))
    g["color"] = [cmyk_to_hex(*row) for row in g[["C_FOND", "M_FOND", "J_FOND", "N_FOND"]].itertuples(index=False)]
    g = g.rename(columns={"NOTATION": "notation", "DESCR": "description", "CODE_LEG": "legend_code", "CARTE": "sheet"})
    g = unique_legend_codes(g[["notation", "description", "legend_code", "sheet", "color", "geometry"]])
    legend = (
        g.drop(columns="geometry")
        .assign(area_km2=g.geometry.area / 1e6)
        .groupby(["legend_code", "notation", "description", "color"], dropna=False)
        .agg(polygons=("sheet", "size"), area_km2=("area_km2", "sum"))
        .reset_index()
        .sort_values("legend_code")
    )
    legend["area_km2"] = legend["area_km2"].round(2)
    legend_rows = json.loads(legend.to_json(orient="records", force_ascii=False))
    # Features carry only the legend code; the app looks up text and colour in legend.json.
    return g[["legend_code", "notation", "sheet", "geometry"]], legend_rows


def build_faults(raw: Path, dept: str) -> gpd.GeoDataFrame:
    g = gpd.read_file(layer_path(raw, dept, "L_STRUCT"))
    g["kind"] = g["DESCR"].map(fault_kind)
    g = g[g["kind"].notna()].copy()
    g["certainty"] = g["DESCR"].map(fault_certainty)
    return g.rename(columns={"DESCR": "description"})[["kind", "certainty", "description", "geometry"]]


def build_mineral_sites(raw: Path, dept: str) -> gpd.GeoDataFrame:
    g = gpd.read_file(layer_path(raw, dept, "P_DIVERS"))
    g = g[g["DESCR"].isin(MINERAL_SITE_KINDS)].copy()
    g["kind"] = g["DESCR"].map(MINERAL_SITE_KINDS)
    g["substances"] = g["ATTR"].map(lambda a: ",".join(parse_substances(a)))
    g["attr"] = g["ATTR"].where(g["ATTR"].notna(), None)
    return g.rename(columns={"DESCR": "description"})[["kind", "description", "substances", "attr", "geometry"]]


def build_veins(raw: Path, dept: str) -> gpd.GeoDataFrame:
    g = gpd.read_file(layer_path(raw, dept, "L_DIVERS"))
    g = g[g["DESCR"].str.contains("filon", case=False, na=False)].copy()
    return g.rename(columns={"DESCR": "description"})[["description", "geometry"]]


def to_web(g: gpd.GeoDataFrame, tolerance: float | None, coverage: bool = False) -> gpd.GeoDataFrame:
    """Simplify in Lambert-93 and reproject to WGS84.

    coverage=True simplifies the polygons together, keeping shared edges shared;
    otherwise each feature is simplified on its own. Lines that would be written
    as a single point (shorter than the output precision) are dropped.
    """
    if g.crs is None or g.crs.to_epsg() != SOURCE_CRS:
        raise ValueError(f"expected EPSG:{SOURCE_CRS}, got {g.crs}")
    g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()
    if tolerance and coverage:
        g["geometry"] = shapely.coverage_simplify(g.geometry.values, tolerance)
    elif tolerance:
        g["geometry"] = g.geometry.simplify(tolerance, preserve_topology=True)
    g = g.to_crs(4326)
    lines = g.geom_type.isin(["LineString", "MultiLineString"])
    if lines.any():
        snapped = shapely.set_precision(g.geometry.values, MIN_LINE_DEG)
        g = g[~lines | (shapely.length(snapped) > 0)]
    return g


def write_geojson(g: gpd.GeoDataFrame, path: Path) -> int:
    path.unlink(missing_ok=True)
    g.to_file(
        path,
        driver="GeoJSON",
        engine="pyogrio",
        layer_options={"COORDINATE_PRECISION": COORDINATE_DECIMALS, "RFC7946": "YES"},
    )
    return path.stat().st_size


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dept", default="007")
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    ap.add_argument("--boreholes", type=Path, default=BOREHOLES_SNAPSHOT, help="BSS GeoJSON from fetch-boreholes")
    ap.add_argument("--out", type=Path, default=ROOT / "web/public/data")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    geology, legend = build_geology(args.raw, args.dept)
    layers = {
        "geology": to_web(geology, SIMPLIFY_M["geology"], coverage=True),
        "faults": to_web(build_faults(args.raw, args.dept), SIMPLIFY_M["faults"]),
        "mineral_sites": to_web(build_mineral_sites(args.raw, args.dept), None),
        "veins": to_web(build_veins(args.raw, args.dept), SIMPLIFY_M["veins"]),
    }
    summary = {}
    for name, g in layers.items():
        size = write_geojson(g, args.out / f"{name}.geojson")
        summary[name] = {"features": len(g), "bytes": size}
        print(f"{name:14s} {len(g):6d} features  {size / 1e6:6.2f} MB")

    boreholes_raw = args.boreholes
    if boreholes_raw.exists():
        holes = build_boreholes(boreholes_raw)
        (args.out / "boreholes.json").write_text(json.dumps(holes, ensure_ascii=False, separators=(",", ":")))
        summary["boreholes"] = {"features": len(holes)}
        print(f"boreholes      {len(holes):6d} holes")
    else:
        print(f"boreholes      skipped (run fetch-boreholes to create {boreholes_raw})")

    (args.out / "legend.json").write_text(json.dumps(legend, ensure_ascii=False, indent=1))
    bounds = layers["geology"].total_bounds.round(5).tolist()
    meta = {
        "department": args.dept,
        "built": date.today().isoformat(),
        "bounds_wgs84": bounds,
        "layers": summary,
        "source": "BRGM, BD Charm-50 (cartes géologiques départementales harmonisées à 1/50 000)",
        "source_url": f"https://infoterre.brgm.fr/telechargements/BDCharm50/GEO050K_HARM_{args.dept}.zip",
        "source_updated": file_date(layer_path(args.raw, args.dept, "S_FGEOL")),
        "boreholes_source": "BRGM, Banque du sous-sol (BSS), WFS geoservices.brgm.fr",
        "boreholes_retrieved": retrieved_date(boreholes_raw) if boreholes_raw.exists() else None,
        "licence": LICENCE,
    }
    (args.out / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"legend entries {len(legend)}; bounds {bounds}")
    # Hosts and district areas come from the unsimplified polygons, not geology.geojson.
    ask_index = write_ask_index(args.out, geology.to_crs(4326))
    print(f"ask index      {ask_index.stat().st_size / 1e3:6.1f} kB")


if __name__ == "__main__":
    main()

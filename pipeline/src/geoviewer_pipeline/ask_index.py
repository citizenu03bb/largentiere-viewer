"""Precompute what "Ask the map" needs from the polygons, so the browser need not do geometry.

Reads the web layers this package writes (geology.geojson, boreholes.json,
mineral_sites.geojson) and writes ask_index.json:

- host: the legend code of the polygon under each borehole (by id) and mineral site
  (by feature index), or null off the map;
- district_area_km2: each formation's area inside the Largentière district;
- district_bounds: each formation's bounds inside the district, to frame an answer.

Same rules as ask/src/geoviewer_ask/mapdata.py, so both engines see the same numbers.

Usage: uv run python -m geoviewer_pipeline.ask_index [--data ../web/public/data]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[3]
# Largentière district (min_lon, min_lat, max_lon, max_lat), as in the borehole download.
DISTRICT = (4.14, 44.44, 4.46, 44.66)


def host_codes(geology: gpd.GeoDataFrame, lonlats: list[tuple[float, float]]) -> list[int | None]:
    """Legend code of the polygon each point lies within (the first, if polygons overlap)."""
    if not lonlats:
        return []
    points = gpd.GeoDataFrame(
        {"i": range(len(lonlats))},
        geometry=gpd.points_from_xy([p[0] for p in lonlats], [p[1] for p in lonlats]),
        crs=geology.crs,
    )
    joined = gpd.sjoin(points, geology, how="left", predicate="within").drop_duplicates("i").sort_values("i")
    return [None if code != code else int(code) for code in joined["legend_code"]]  # code != code: NaN


def build_ask_index(data_dir: Path) -> dict:
    geology = gpd.read_file(data_dir / "geology.geojson", engine="pyogrio")[["legend_code", "geometry"]]
    holes_path = data_dir / "boreholes.json"
    holes = json.loads(holes_path.read_text()) if holes_path.exists() else []
    sites = json.loads((data_dir / "mineral_sites.geojson").read_text())["features"]

    hole_hosts = host_codes(geology, [(h["lon"], h["lat"]) for h in holes])
    site_hosts = host_codes(geology, [tuple(f["geometry"]["coordinates"][:2]) for f in sites])

    clip = gpd.clip(geology, box(*DISTRICT))
    metric = clip.to_crs(2154)
    areas = metric.geometry.area.groupby(metric["legend_code"]).sum() / 1e6
    district_area = {str(int(k)): round(float(v), 2) for k, v in areas.items() if v > 0.005}
    bounds = clip.geometry.bounds.groupby(clip["legend_code"]).agg({"minx": "min", "miny": "min", "maxx": "max", "maxy": "max"})
    district_bounds = {str(int(k)): [round(float(x), 5) for x in row] for k, row in bounds.iterrows()}

    return {
        "district": list(DISTRICT),
        "host": {"boreholes": {h["id"]: c for h, c in zip(holes, hole_hosts)}, "sites": site_hosts},
        "district_area_km2": district_area,
        "district_bounds": district_bounds,
    }


def write_ask_index(data_dir: Path) -> Path:
    out = data_dir / "ask_index.json"
    out.write_text(json.dumps(build_ask_index(data_dir), separators=(",", ":")))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=ROOT / "web/public/data")
    args = ap.parse_args(argv)
    out = write_ask_index(args.data)
    print(f"ask index      {out.stat().st_size / 1e3:6.1f} kB")


if __name__ == "__main__":
    main()

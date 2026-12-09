"""The map's own data, as the web app loads it, plus each point's host formation.

Hosts, district areas and district bounds come from ask_index.json, which the pipeline
computes on the unsimplified polygons (the browser engine reads the same file). The
methods that compute them from `geology` are the fallback when that file is missing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "web/public/data"
# Largentière district (min_lon, min_lat, max_lon, max_lat), as in the borehole download.
DISTRICT = (4.14, 44.44, 4.46, 44.66)


@dataclass
class MapData:
    legend: dict[int, dict]
    boreholes: list[dict]
    sites: list[dict]
    geology: gpd.GeoDataFrame
    district_area_km2: dict[int, float] = field(default_factory=dict)
    district_bounds: dict[int, tuple[float, float, float, float]] | None = None

    @classmethod
    def load(cls, data_dir: Path = DATA_DIR) -> MapData:
        legend = {row["legend_code"]: row for row in json.loads((data_dir / "legend.json").read_text())}
        boreholes = json.loads((data_dir / "boreholes.json").read_text())
        site_fc = json.loads((data_dir / "mineral_sites.geojson").read_text())
        sites = []
        for index, f in enumerate(site_fc["features"]):
            lon, lat = f["geometry"]["coordinates"][:2]
            p = f["properties"]
            substances = [s for s in (p.get("substances") or "").split(",") if s]
            sites.append({"index": index, "lon": lon, "lat": lat, "kind": p["kind"], "description": p["description"], "substances": substances})
        geology = gpd.read_file(data_dir / "geology.geojson", engine="pyogrio")[["legend_code", "geometry"]]
        data = cls(legend, boreholes, sites, geology)
        index_path = data_dir / "ask_index.json"
        if index_path.exists():
            data._use_index(json.loads(index_path.read_text()))
        else:
            data._attach_host_formations()
            data._district_areas()
        return data

    def _use_index(self, index: dict) -> None:
        """Take hosts, district areas and bounds from the pipeline's ask_index.json."""
        holes = index["host"]["boreholes"]
        for h in self.boreholes:
            h["formation"] = holes.get(h["id"])
        for s, code in zip(self.sites, index["host"]["sites"], strict=True):
            s["formation"] = code
        self.district_area_km2 = {int(k): v for k, v in index["district_area_km2"].items()}
        self.district_bounds = {int(k): tuple(v) for k, v in index["district_bounds"].items()}

    def _attach_host_formations(self) -> None:
        """Set `formation` on every borehole and site: the legend code of the polygon it sits on."""
        for records in (self.boreholes, self.sites):
            if not records:
                continue
            points = gpd.GeoDataFrame(
                {"i": range(len(records))},
                geometry=gpd.points_from_xy([r["lon"] for r in records], [r["lat"] for r in records]),
                crs=self.geology.crs,
            )
            joined = gpd.sjoin(points, self.geology, how="left", predicate="within").drop_duplicates("i")
            for i, code in zip(joined["i"], joined["legend_code"]):
                records[i]["formation"] = None if code != code else int(code)  # NaN check

    def _district_areas(self) -> None:
        clip = gpd.clip(self.geology, box(*DISTRICT))
        metric = clip.to_crs(2154)
        areas = metric.geometry.area.groupby(metric["legend_code"]).sum() / 1e6
        self.district_area_km2 = {int(k): round(float(v), 2) for k, v in areas.items() if v > 0}

    def formation_at(self, lon: float, lat: float) -> int | None:
        """Legend code of the polygon at this point, or None off the map."""
        from shapely.geometry import Point

        hits = self.geology[self.geology.geometry.contains(Point(lon, lat))]
        return int(hits["legend_code"].iloc[0]) if not hits.empty else None

    def formation_bounds(self, codes: list[int]) -> tuple[float, float, float, float] | None:
        """Bounds of these formations inside the district, or None if absent there."""
        if not codes:
            return None
        if self.district_bounds is not None:
            boxes = [self.district_bounds[c] for c in codes if c in self.district_bounds]
            if not boxes:
                return None
            return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
        g = self.geology[self.geology["legend_code"].isin(codes)]
        g = g.cx[DISTRICT[0] : DISTRICT[2], DISTRICT[1] : DISTRICT[3]]
        if g.empty:
            return None
        minx, miny, maxx, maxy = gpd.clip(g, box(*DISTRICT)).total_bounds
        return (float(minx), float(miny), float(maxx), float(maxy))

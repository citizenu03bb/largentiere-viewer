import json

import geopandas as gpd
from shapely.geometry import box

from geoviewer_pipeline.ask_index import build_ask_index


def square(code, x0, y0, size):
    ring = [[x0, y0], [x0 + size, y0], [x0 + size, y0 + size], [x0, y0 + size], [x0, y0]]
    return {"type": "Feature", "properties": {"legend_code": code}, "geometry": {"type": "Polygon", "coordinates": [ring]}}


def point(lon, lat):
    return {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [lon, lat]}}


def test_hosts_areas_and_bounds(tmp_path):
    # Formation 1 straddles the district's west edge (4.14); formation 2 lies outside it.
    geology = gpd.GeoDataFrame(
        {"legend_code": [1, 2]}, geometry=[box(4.10, 44.50, 4.20, 44.60), box(3.90, 44.50, 4.00, 44.60)], crs=4326
    )
    (tmp_path / "boreholes.json").write_text(json.dumps([{"id": "A", "lon": 4.15, "lat": 44.55}, {"id": "B", "lon": 5.0, "lat": 44.55}]))
    sites = {"type": "FeatureCollection", "features": [point(3.95, 44.55), point(4.19, 44.59)]}
    (tmp_path / "mineral_sites.geojson").write_text(json.dumps(sites))

    ix = build_ask_index(tmp_path, geology)

    assert ix["host"] == {"boreholes": {"A": 1, "B": None}, "sites": [2, 1]}
    assert list(ix["district_area_km2"]) == ["1"]
    assert 20 < ix["district_area_km2"]["1"] < 70  # 0.06 x 0.10 degree at 44.5 N, about 53 km²
    assert ix["district_bounds"] == {"1": [4.14, 44.5, 4.2, 44.6]}


def _points(tmp_path, lon, lat):
    (tmp_path / "boreholes.json").write_text(json.dumps([{"id": "A", "lon": lon, "lat": lat}]))
    (tmp_path / "mineral_sites.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [point(lon, lat)]}))


def test_tiny_formation_is_kept_with_zero_area(tmp_path):
    # L2: a 10 m x 10 m outcrop inside the district rounds to 0.0 km² but is still listed.
    big = box(4.20, 44.50, 4.30, 44.60)
    tiny = box(800000, 6380000, 800010, 6380010)  # Lambert-93 metres
    tiny = gpd.GeoSeries([tiny], crs=2154).to_crs(4326).iloc[0]
    geology = gpd.GeoDataFrame({"legend_code": [1, 2]}, geometry=[big, tiny], crs=4326)
    lon, lat = tiny.centroid.x, tiny.centroid.y
    assert 4.14 < lon < 4.46 and 44.44 < lat < 44.66, "fixture must lie in the district"
    _points(tmp_path, 4.25, 44.55)

    ix = build_ask_index(tmp_path, geology)

    assert ix["district_area_km2"]["2"] == 0.0
    assert ix["district_area_km2"]["1"] > 50
    assert "2" in ix["district_bounds"]


def test_hosts_come_from_the_geology_passed_not_from_geojson_in_the_folder(tmp_path):
    # M2: a stale or simplified geology.geojson beside the points must be ignored.
    decoy = {"type": "FeatureCollection", "features": [square(99, 4.10, 44.50, 0.20)]}
    (tmp_path / "geology.geojson").write_text(json.dumps(decoy))
    _points(tmp_path, 4.25, 44.55)
    geology = gpd.GeoDataFrame({"legend_code": [7]}, geometry=[box(4.10, 44.50, 4.30, 44.70)], crs=4326)

    ix = build_ask_index(tmp_path, geology)

    assert ix["host"] == {"boreholes": {"A": 7}, "sites": [7]}
    assert list(ix["district_area_km2"]) == ["7"]


def test_geology_in_lambert93_is_reprojected(tmp_path):
    _points(tmp_path, 4.25, 44.55)
    g = gpd.GeoDataFrame({"legend_code": [7]}, geometry=[box(4.10, 44.50, 4.30, 44.70)], crs=4326).to_crs(2154)
    assert build_ask_index(tmp_path, g)["host"]["sites"] == [7]

import json

from geoviewer_pipeline.ask_index import build_ask_index


def square(code, x0, y0, size):
    ring = [[x0, y0], [x0 + size, y0], [x0 + size, y0 + size], [x0, y0 + size], [x0, y0]]
    return {"type": "Feature", "properties": {"legend_code": code}, "geometry": {"type": "Polygon", "coordinates": [ring]}}


def point(lon, lat):
    return {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [lon, lat]}}


def test_hosts_areas_and_bounds(tmp_path):
    # Formation 1 straddles the district's west edge (4.14); formation 2 lies outside it.
    geology = {"type": "FeatureCollection", "features": [square(1, 4.10, 44.50, 0.10), square(2, 3.90, 44.50, 0.10)]}
    (tmp_path / "geology.geojson").write_text(json.dumps(geology))
    (tmp_path / "boreholes.json").write_text(json.dumps([{"id": "A", "lon": 4.15, "lat": 44.55}, {"id": "B", "lon": 5.0, "lat": 44.55}]))
    sites = {"type": "FeatureCollection", "features": [point(3.95, 44.55), point(4.19, 44.59)]}
    (tmp_path / "mineral_sites.geojson").write_text(json.dumps(sites))

    ix = build_ask_index(tmp_path)

    assert ix["host"] == {"boreholes": {"A": 1, "B": None}, "sites": [2, 1]}
    assert list(ix["district_area_km2"]) == ["1"]
    assert 20 < ix["district_area_km2"]["1"] < 70  # 0.06 x 0.10 degree at 44.5 N, about 53 km²
    assert ix["district_bounds"] == {"1": [4.14, 44.5, 4.2, 44.6]}

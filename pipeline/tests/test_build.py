import geopandas as gpd
import pytest
from shapely.geometry import LineString

from geoviewer_pipeline.build import (
    cmyk_to_hex,
    fault_certainty,
    fault_kind,
    parse_substances,
    to_web,
)


@pytest.mark.parametrize(
    ("cmyk", "expected"),
    [
        ((0, 0, 0, 0), "#ffffff"),
        ((0, 0, 0, 100), "#000000"),
        ((100, 0, 0, 0), "#00ffff"),
        ((0, 50, 100, 0), "#ff8000"),
        ((-1, -1, -1, -1), None),
    ],
)
def test_cmyk_to_hex(cmyk, expected):
    assert cmyk_to_hex(*cmyk) == expected


@pytest.mark.parametrize(
    ("attr", "expected"),
    [
        ("6-4012/bar-Pb", ["Ba", "Pb"]),
        ("1-4008/Pb-Zn", ["Pb", "Zn"]),
        ("6-4011/Au", ["Au"]),
        ("Galène/Argent", ["Pb", "Ag"]),
        ("Fluorine/Barytine", ["F", "Ba"]),
        ("4-4007", []),
        ("Entrée de galerie de mine abandonnée", []),
        (None, []),
        ("", []),
    ],
)
def test_parse_substances(attr, expected):
    assert parse_substances(attr) == expected


def test_fault_classification():
    assert fault_kind("Faille observée, visible, de cinématique non précisée") == "fault"
    assert fault_kind("Chevauchement, base de nappe ou faille inverse visible") == "thrust"
    assert fault_kind("Faille en décrochement indifférencié, masquée ou supposée") == "strike_slip"
    assert fault_kind("Trajectoire de schistosité ou de foliation") is None
    assert fault_certainty("Faille supposée, masquée, hypothétique") == "inferred"
    assert fault_certainty("Faille observée, visible") == "observed"


def test_to_web_reprojects_lambert93_to_wgs84():
    # A short segment near Largentière, in Lambert-93 metres.
    g = gpd.GeoDataFrame({"geometry": [LineString([(800000, 6380000), (800100, 6380000)])]}, crs=2154)
    out = to_web(g, tolerance=None)
    assert out.crs.to_epsg() == 4326
    lon, lat = out.geometry.iloc[0].coords[0]
    assert 4.0 < lon < 4.6 and 44.4 < lat < 44.8


def test_to_web_rejects_unexpected_crs():
    g = gpd.GeoDataFrame({"geometry": [LineString([(4.2, 44.5), (4.3, 44.5)])]}, crs=4326)
    with pytest.raises(ValueError):
        to_web(g, tolerance=None)

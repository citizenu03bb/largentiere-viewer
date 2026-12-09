from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point, Polygon

from geoviewer_pipeline.ask_index import host_codes
from geoviewer_pipeline.build import (
    SIMPLIFY_M,
    build_geology,
    cmyk_to_hex,
    fault_certainty,
    fault_kind,
    parse_substances,
    to_web,
    unique_legend_codes,
)

RAW = Path(__file__).resolve().parents[2] / "data/raw"
have_raw = lambda dept: (RAW / f"GEO050K_HARM_{dept}").exists()  # noqa: E731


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


def overlapping_pairs(g):
    geoms = np.asarray(g.geometry.values)
    left, _ = shapely.STRtree(geoms).query(geoms, predicate="overlaps")
    return len(left) // 2  # each pair is found both ways


def wiggly_neighbours():
    xs = np.linspace(0, 1000, 201)
    edge = [(x, 500 + 6 * np.sin(x / 7.0) + 4 * np.sin(x / 3.1)) for x in xs]
    x0, y0 = 800000, 6380000
    shift = lambda pts: [(x0 + x, y0 + y) for x, y in pts]  # noqa: E731
    lower = Polygon(shift([(0, 0), (1000, 0)] + edge[::-1]))
    upper = Polygon(shift(edge + [(1000, 1000), (0, 1000)]))
    return gpd.GeoDataFrame({"legend_code": [1, 2]}, geometry=[lower, upper], crs=2154)


def test_to_web_coverage_keeps_shared_edges_shared():
    g = wiggly_neighbours()
    out = to_web(g, 10.0, coverage=True)
    assert len(out) == 2 and overlapping_pairs(out) == 0
    assert out.geometry.is_valid.all()
    # the simplification did something
    assert sum(len(x.exterior.coords) for x in out.geometry) < sum(len(x.exterior.coords) for x in g.to_crs(4326).geometry)
    # and the two polygons still tile the same area, with no gap along the edge
    assert out.geometry.union_all().area == pytest.approx(g.to_crs(4326).geometry.union_all().area, rel=0.01)


def test_to_web_per_polygon_path_is_unchanged_by_default():
    out = to_web(wiggly_neighbours(), 10.0)  # coverage defaults to False
    assert len(out) == 2 and out.geometry.is_valid.all()


def test_to_web_drops_lines_that_collapse_at_output_precision():
    # L1: 0.01 m is far below the 5-decimal (about 1 m) output precision.
    g = gpd.GeoDataFrame(
        {"id": ["tiny", "long"]},
        geometry=[LineString([(800000, 6380000), (800000.01, 6380000)]), LineString([(800000, 6380000), (800100, 6380000)])],
        crs=2154,
    )
    out = to_web(g, None)
    assert list(out["id"]) == ["long"]


def test_to_web_drops_collapsed_parts_of_a_multiline_only_when_all_collapse():
    from shapely.geometry import MultiLineString

    tiny = [(800000, 6380000), (800000.01, 6380000)]
    long = [(800000, 6380000), (800100, 6380000)]
    g = gpd.GeoDataFrame({"id": ["tiny", "mixed"]}, geometry=[MultiLineString([tiny, tiny]), MultiLineString([tiny, long])], crs=2154)
    assert list(to_web(g, None)["id"]) == ["mixed"]


def test_to_web_leaves_points_alone():
    g = gpd.GeoDataFrame({"id": [1, 2]}, geometry=[Point(800000, 6380000), Point(800000.01, 6380000)], crs=2154)
    assert len(to_web(g, None)) == 2


def legend_frame(rows):
    n = len(rows)
    return gpd.GeoDataFrame(
        {
            "legend_code": [r[0] for r in rows],
            "notation": [r[1] for r in rows],
            "description": [r[2] for r in rows],
            "color": ["#aaaaaa"] * n,
        },
        geometry=[Point(i, i) for i in range(n)],
        crs=2154,
    )


def test_unique_legend_codes_rekeys_a_reused_code():
    g = legend_frame([(85, "pâ", "Poudingue"), (85, "L", "Lias"), (85, "L", "Lias"), (7, "t2", "Trias")])
    out = unique_legend_codes(g)
    assert list(out["legend_code"]) == [85001, 85, 85, 7]  # sorted notations: "L" < "pâ"
    assert out.groupby("legend_code")["notation"].nunique().max() == 1
    assert list(g["legend_code"]) == [85, 85, 85, 7]  # input untouched


def test_unique_legend_codes_leaves_clean_frames_alone():
    g = legend_frame([(1, "a", "A"), (2, "b", "B"), (1, "a", "A")])
    assert list(unique_legend_codes(g)["legend_code"]) == [1, 2, 1]


def test_unique_legend_codes_rejects_two_descriptions_for_one_unit():
    g = legend_frame([(5, "x", "First"), (5, "x", "Second")])
    with pytest.raises(ValueError, match="more than one description"):
        unique_legend_codes(g)


def test_unique_legend_codes_rejects_collisions_with_existing_codes():
    g = legend_frame([(85, "L", "Lias"), (85, "pâ", "Poudingue"), (85001, "z", "Other")])
    with pytest.raises(ValueError, match="collide"):
        unique_legend_codes(g)


@pytest.mark.skipif(not have_raw("007"), reason="data/raw/GEO050K_HARM_007 absent")
def test_geology_007_coverage_has_no_overlaps_and_hosts_audit_site_13():
    geology, _ = build_geology(RAW, "007")
    web = to_web(geology, SIMPLIFY_M["geology"], coverage=True)
    assert overlapping_pairs(web) == 0
    # M2: audit site 13 sits near a contact; the unsimplified polygons host it
    assert host_codes(geology.to_crs(4326), [(3.96335, 44.64156)])[0] is not None


@pytest.mark.parametrize("dept", ["034", "012"])
def test_geology_legend_codes_are_unique_on_real_data(dept):
    if not have_raw(dept):
        pytest.skip(f"data/raw/GEO050K_HARM_{dept} absent")
    geology, legend = build_geology(RAW, dept)
    codes = [e["legend_code"] for e in legend]
    assert len(codes) == len(set(codes))
    assert geology.groupby("legend_code")["notation"].nunique().max() == 1

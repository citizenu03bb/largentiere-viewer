import json

import geopandas as gpd
import pytest
from fastapi.testclient import TestClient
from shapely.geometry import box

from geoviewer_ask.engine import AskEngine, apply_depth_phrases, LegendIndex, Plan, filter_boreholes, filter_sites, validate_citations
from geoviewer_ask.mapdata import MapData
from geoviewer_ask.server import create_app

LEGEND = {
    1: {"legend_code": 1, "notation": "t2", "description": "Grès et conglomérats du Trias inférieur", "color": "#ffcc00", "polygons": 1, "area_km2": 1},
    2: {"legend_code": 2, "notation": "j1", "description": "Calcaires du Lias", "color": "#0000ff", "polygons": 1, "area_km2": 1},
}
HOLES = [
    {"id": "BSS1", "reference": "R1", "lon": 4.20, "lat": 44.50, "depth": 900.0, "purpose": "metals", "substances": ["Pb", "Zn"], "nature": "SONDAGE", "commune": "LARGENTIERE", "place": "", "date": "1975"},
    {"id": "BSS2", "reference": "R2", "lon": 4.40, "lat": 44.50, "depth": 40.0, "purpose": "water", "substances": [], "nature": "PUITS", "commune": "JOYEUSE", "place": "", "date": ""},
]
SITES = [
    {"index": 0, "lon": 4.21, "lat": 44.51, "kind": "stratiform", "description": "Gîte stratiforme", "substances": ["Pb", "Zn"]},
    {"index": 1, "lon": 4.41, "lat": 44.51, "kind": "vein", "description": "Filon", "substances": ["Ba"]},
]


class FakeLLM:
    model = "fake"
    embed_model = "fake-embed"

    def __init__(self, replies=()):
        self.replies = list(replies)
        self.prompts = []

    def chat(self, system, user, schema=None):
        self.prompts.append(user)
        return self.replies.pop(0)

    def embed(self, texts):
        # Two dimensions: "Trias/grès" versus everything else.
        return [[1.0, 0.1] if ("Trias" in t or "grès" in t.lower() or "sandstone" in t.lower()) else [0.1, 1.0] for t in texts]


@pytest.fixture
def data():
    geology = gpd.GeoDataFrame(
        {"legend_code": [1, 2]},
        geometry=[box(4.15, 44.45, 4.30, 44.60), box(4.30, 44.45, 4.45, 44.60)],
        crs=4326,
    )
    d = MapData(LEGEND, [dict(h) for h in HOLES], [dict(s) for s in SITES], geology)
    d._attach_host_formations()
    d._district_areas()
    return d


def plan_json(**over):
    plan = {
        "about_map": True,
        "area": "district",
        "legend_query": None,
        "boreholes": {"include": False, "purposes": [], "substances": [], "min_depth": None, "max_depth": None},
        "sites": {"include": False, "kinds": [], "substances": []},
    }
    plan.update(over)
    return json.dumps(plan)


def test_host_formations_and_district_areas(data):
    assert [h["formation"] for h in data.boreholes] == [1, 2]
    assert [s["formation"] for s in data.sites] == [1, 2]
    assert set(data.district_area_km2) == {1, 2}


def test_plan_parse_keeps_known_values_only():
    raw = plan_json(boreholes={"include": True, "purposes": ["metals", "gold-mining"], "substances": ["Pb", "Pb"], "min_depth": 500, "max_depth": None})
    plan = Plan.parse(raw, "q")
    assert plan.boreholes == {"include": True, "purposes": ["metals"], "substances": ["Pb"], "min_depth": 500.0}


def test_plan_parse_falls_back_on_malformed_output():
    plan = Plan.parse("not json", "which rocks?")
    assert plan.legend_query == "which rocks?" and not plan.boreholes["include"]


def test_filters(data):
    assert [h["id"] for h in filter_boreholes(data.boreholes, {"include": True, "min_depth": 100})] == ["BSS1"]
    assert [h["id"] for h in filter_boreholes(data.boreholes, {"include": True, "purposes": ["water"]})] == ["BSS2"]
    assert filter_boreholes(data.boreholes, {"include": False}) == []
    assert [s["index"] for s in filter_sites(data.sites, {"include": True, "substances": ["Zn"]})] == [0]


def test_validate_citations_drops_invented_references():
    text, cited = validate_citations("Lead sits in sandstone [F-1] [F-99], see [B-BSS1] and [S-7].", {1}, {"BSS1"}, {0})
    assert cited == {"F": [1], "B": ["BSS1"], "S": []}
    assert "[F-99]" not in text and "[S-7]" not in text and text.endswith("see [B-BSS1] and.")


def test_legend_index_search_and_cache(data, tmp_path):
    llm = FakeLLM()
    index = LegendIndex(llm, data.legend, cache_dir=tmp_path)
    assert index.search("Triassic sandstone grès", 1)[0][0] == 1
    assert len(list(tmp_path.glob("legend-*.npy"))) == 1


def test_ask_end_to_end(data, tmp_path):
    plan = plan_json(
        legend_query="grès du Trias",
        boreholes={"include": True, "purposes": ["metals"], "substances": [], "min_depth": None, "max_depth": None},
        sites={"include": True, "kinds": [], "substances": ["Pb"]},
    )
    llm = FakeLLM([plan, "Pb-Zn holes and sites sit on Triassic sandstone [F-1]: [B-BSS1], [S-0]. Also [F-2] and [B-BSS9]."])
    engine = AskEngine(data, llm, LegendIndex(llm, data.legend, cache_dir=tmp_path))
    result = engine.ask("Which rocks host the lead?")
    evidence = llm.prompts[1]
    assert "[F-1] t2" in evidence
    assert "1 of the matched mineral sites lie on it" in evidence and "1 of the matched boreholes start (collar) on it" in evidence
    assert "hosts" not in evidence
    assert result["boreholes"] == ["BSS1"] and result["sites"] == [0]
    assert result["cited"] == {"F": [1, 2], "B": ["BSS1"], "S": [0]}  # [F-2] came from legend search: valid
    assert "[B-BSS9]" not in result["answer"]
    assert result["bbox"] == [4.2, 44.5, 4.21, 44.51]


def test_ask_refuses_off_topic(data, tmp_path):
    llm = FakeLLM([plan_json(about_map=False)])
    engine = AskEngine(data, llm, LegendIndex(llm, data.legend, cache_dir=tmp_path))
    result = engine.ask("What is the capital of Italy?")
    assert "not about the map" in result["answer"] and len(llm.prompts) == 1


def test_district_area_excludes_sites_outside(data, tmp_path):
    data.sites.append({"index": 2, "lon": 4.70, "lat": 45.0, "kind": "vein", "description": "Filon", "substances": ["Pb"], "formation": None})
    sites = {"include": True, "kinds": [], "substances": ["Pb"]}
    for area, expected in (("district", [0]), ("ardeche", [0, 2])):
        llm = FakeLLM([plan_json(area=area, sites=sites), "ok"])
        engine = AskEngine(data, llm, LegendIndex(llm, data.legend, cache_dir=tmp_path))
        assert engine.ask("Where is the lead?")["sites"] == expected


def test_points_off_the_map_have_no_formation_tag(data, tmp_path):
    data.sites.append({"index": 2, "lon": 4.459, "lat": 44.65, "kind": "vein", "description": "Filon", "substances": ["Pb"], "formation": None})
    llm = FakeLLM([plan_json(sites={"include": True, "kinds": [], "substances": ["Pb"]}), "ok"])
    AskEngine(data, llm, LegendIndex(llm, data.legend, cache_dir=tmp_path)).ask("Lead sites?")
    assert "[F-None]" not in llm.prompts[1] and "on no mapped formation" in llm.prompts[1]


def test_api(data, tmp_path):
    llm = FakeLLM([plan_json(legend_query="calcaires"), "Limestone [F-2]."])
    client = TestClient(create_app(AskEngine(data, llm, LegendIndex(llm, data.legend, cache_dir=tmp_path))))
    assert client.get("/api/health").json() == {"ok": True, "model": "fake"}
    r = client.post("/api/ask", json={"question": "Where is the limestone?"})
    assert r.status_code == 200 and r.json()["formations"] == [2]
    assert client.post("/api/ask", json={"question": ""}).status_code == 422


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Which boreholes are deeper than 500 m?", {"min_depth": 500.0}),
        ("Quels forages font plus de 1 000 mètres ?", {"min_depth": 1000.0}),
        ("Wells shallower than 50 m", {"max_depth": 50.0}),
        ("Boreholes over 100 m but less than 300 m", {"min_depth": 100.0, "max_depth": 300.0}),
    ],
)
def test_depth_phrases_override_the_model(question, expected):
    swapped = Plan.parse(plan_json(boreholes={"include": True, "purposes": [], "substances": [], "min_depth": None, "max_depth": 500}), question)
    plan = apply_depth_phrases(swapped, question)
    got = {k: v for k, v in plan.boreholes.items() if k in ("min_depth", "max_depth")}
    assert got == expected and plan.boreholes["include"]


def test_no_depth_phrase_keeps_plan():
    plan = Plan.parse(plan_json(boreholes={"include": True, "purposes": ["water"], "substances": [], "min_depth": 10, "max_depth": None}), "Water wells?")
    assert apply_depth_phrases(plan, "Water wells?").boreholes["min_depth"] == 10.0

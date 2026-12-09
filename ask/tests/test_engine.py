import tempfile
from pathlib import Path

import numpy as np
import json

import geopandas as gpd
import pytest
from fastapi.testclient import TestClient
from shapely.geometry import box

from geoviewer_ask.engine import PURPOSES, SUBSTANCES, AskEngine, apply_depth_phrases, apply_question_rules, LegendIndex, Plan, filter_boreholes, filter_sites, validate_citations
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


@pytest.mark.parametrize(
    ("limits", "expected"),
    [
        ({"min_depth": 30, "max_depth": 1000}, ["BSS1", "BSS2"]),  # a band: both limits apply
        ({"min_depth": 100, "max_depth": 500}, []),  # a band holding neither hole
        ({"min_depth": 1000, "max_depth": 50}, ["BSS2"]),  # "deeper than 1,000 m or shallower than 50 m"
        ({"min_depth": 500, "max_depth": 100}, ["BSS1", "BSS2"]),
    ],
)
def test_inverted_depth_limits_mean_or(data, limits, expected):
    """A minimum above the maximum used to match nothing: it now keeps the depths outside the band."""
    assert [h["id"] for h in filter_boreholes(data.boreholes, {"include": True, **limits})] == expected


def test_deeper_or_shallower_question_finds_boreholes(data):
    question = "Which boreholes are deeper than 1,500 m or shallower than 50 m?"
    plan = apply_depth_phrases(Plan.parse(plan_json(), question), question)
    assert [h["id"] for h in filter_boreholes(data.boreholes, plan.boreholes)] == ["BSS2"]


def test_validate_citations_drops_invented_references():
    text, cited = validate_citations("Lead sits in sandstone [F-1] [F-99], see [B-BSS1] and [S-7].", {1}, {"BSS1"}, {0})
    assert cited == {"F": [1], "B": ["BSS1"], "S": [], "M": [], "C": []}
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
    assert result["cited"] == {"F": [1, 2], "B": ["BSS1"], "S": [0], "M": [], "C": []}  # [F-2] came from legend search: valid
    assert "[B-BSS9]" not in result["answer"]
    assert result["bbox"] == [4.2, 44.5, 4.21, 44.51]


def test_formation_with_no_measurable_area_reads_as_under_a_hundredth_of_a_km2(data, tmp_path):
    data.district_area_km2[2] = 0.0
    llm = FakeLLM([plan_json(legend_query="calcaires"), "ok"])
    AskEngine(data, llm, LegendIndex(llm, data.legend, cache_dir=tmp_path)).ask("Where is the limestone?")
    evidence = llm.prompts[1]
    assert "[F-2] j1" in evidence and "< 0.01 km² in the district" in evidence
    assert "0.0 km²" not in evidence and "not mapped in the district" not in evidence


def test_formation_absent_from_the_district_is_still_not_mapped(data, tmp_path):
    del data.district_area_km2[2]
    llm = FakeLLM([plan_json(legend_query="calcaires"), "ok"])
    AskEngine(data, llm, LegendIndex(llm, data.legend, cache_dir=tmp_path)).ask("Where is the limestone?")
    assert "not mapped in the district" in llm.prompts[1]


def test_load_takes_hosts_areas_and_bounds_from_ask_index(tmp_path):
    (tmp_path / "legend.json").write_text(json.dumps(list(LEGEND.values())))
    (tmp_path / "boreholes.json").write_text(json.dumps(HOLES))
    feats = [
        {"type": "Feature", "properties": {"kind": s["kind"], "description": s["description"], "substances": ",".join(s["substances"])},
         "geometry": {"type": "Point", "coordinates": [s["lon"], s["lat"]]}}
        for s in SITES
    ]
    (tmp_path / "mineral_sites.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    # Geometry says formation 1 west of 4.30, formation 2 east of it ...
    geology = gpd.GeoDataFrame({"legend_code": [1, 2]}, geometry=[box(4.15, 44.45, 4.30, 44.60), box(4.30, 44.45, 4.45, 44.60)], crs=4326)
    geology.to_file(tmp_path / "geology.geojson", driver="GeoJSON")
    # ... the index says otherwise, and the index must win.
    index = {
        "district": [4.14, 44.44, 4.46, 44.66],
        "host": {"boreholes": {"BSS1": 2, "BSS2": None}, "sites": [2, 1]},
        "district_area_km2": {"1": 0.0, "2": 12.5},
        "district_bounds": {"1": [4.2, 44.5, 4.21, 44.51], "2": [4.3, 44.46, 4.4, 44.52]},
    }
    (tmp_path / "ask_index.json").write_text(json.dumps(index))

    data = MapData.load(tmp_path)

    assert [h["formation"] for h in data.boreholes] == [2, None]
    assert [s["formation"] for s in data.sites] == [2, 1]
    assert data.district_area_km2 == {1: 0.0, 2: 12.5}
    assert data.formation_bounds([1]) == (4.2, 44.5, 4.21, 44.51)
    assert data.formation_bounds([1, 2]) == (4.2, 44.46, 4.4, 44.52)
    assert data.formation_bounds([99]) is None

    # Without the index the same folder falls back to the geometry.
    (tmp_path / "ask_index.json").unlink()
    fallback = MapData.load(tmp_path)
    assert [h["formation"] for h in fallback.boreholes] == [1, 2]
    assert fallback.district_bounds is None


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
    assert client.get("/api/health").json() == {"ok": True, "model": "fake", "favourability": False}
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


# --- favourability -------------------------------------------------------------------

def make_fav():
    """A 2 x 2 evidence image over the test map: west column on the Trias, east column not."""
    from geoviewer_ask.favourability import Favourability

    evidence = np.zeros((2, 2, 4), np.uint8)
    evidence[..., 3] = 255
    evidence[:, 0, :3] = [255, 255, 128]  # Trias, at the contact, fault ~0.5 km away
    evidence[:, 1, :3] = [128, 0, 255]  # not Trias, far from the contact, on a fault
    meta = {
        "bounds": [4.15, 44.45, 4.45, 44.60],
        "weights": {"host": 0.5, "contact": 0.3, "faults": 0.2},
        "contact_reach_m": 3000.0,
        "fault_reach_m": 1000.0,
        "score_quantiles": [round(i / 1000, 3) for i in range(1001)],
        "test": {"sites_on_trias": 9, "sites_in_trias_cells": 8, "within_trias_auc": 0.74, "within_trias_auc_ci90": [0.61, 0.86]},
        "formations": {"district": [{"legend_code": 1, "km2": 10.0, "mean_score": 0.9, "share_top1": 0.5, "share_top3": 1.0, "share_top10": 1.0}]},
    }
    return Favourability(meta, evidence)


def test_cell_lookup_matches_the_app_encoding():
    fav = make_fav()
    west = fav.cell_at(4.20, 44.50)
    assert west.trias and west.contact == 1.0 and west.score == pytest.approx(0.5 + 0.3 + 0.2 * 128 / 255)
    assert west.top == pytest.approx(1 - west.score, abs=0.002)
    east = fav.cell_at(4.40, 44.50)
    assert not east.trias and east.score == pytest.approx(0.2)
    assert fav.cell_at(5.0, 44.50) is None


def test_model_line_counts_the_deposits_in_trias_cells_not_those_on_trias_polygons(data):
    llm = FakeLLM([plan_json(), "Ranked by the model [M-model]."])
    engine = AskEngine(data, llm, LegendIndex(llm, data.legend, cache_dir=Path(tempfile.mkdtemp())), fav=make_fav())
    engine.ask("Why does this cell rank high?", cell=(4.20, 44.50))
    evidence = llm.prompts[-1]
    assert "the 8 known deposits rank above a random cell" in evidence
    assert "the 9 known deposits" not in evidence


def test_favourability_question_cites_model_cell_and_formation(data):
    llm = FakeLLM([
        plan_json(),  # the model misses the favourability flag: the wording sets it
        "This cell ranks high because it is on the Trias [C-cell] in the arkoses [F-1], per the model [M-model]. Also [C-other] [M-x].",
    ])
    engine = AskEngine(data, llm, LegendIndex(llm, data.legend, cache_dir=Path(tempfile.mkdtemp())), fav=make_fav())
    result = engine.ask("Why does this cell rank high?", cell=(4.20, 44.50))
    evidence = llm.prompts[-1]
    assert "[M-model]" in evidence and "[C-cell]" in evidence and "Formation at the cell: [F-1]" in evidence
    assert "NE-SW faults younger than the ore" in evidence
    assert result["cited"]["C"] == ["cell"] and result["cited"]["M"] == ["model"] and result["cited"]["F"] == [1]
    assert "[C-other]" not in result["answer"] and "[M-x]" not in result["answer"]
    assert result["filters"]["favourability"] and result["filters"]["cell"]
    assert any("NE-SW" in n for n in result["notes"])
    assert result["bbox"] == [4.20, 44.50, 4.20, 44.50]


def test_no_model_citations_without_the_layer(data):
    llm = FakeLLM([plan_json(favourability=True), "Ranked by [M-model] on [F-1]."])
    engine = AskEngine(data, llm, LegendIndex(llm, data.legend, cache_dir=Path(tempfile.mkdtemp())), fav=None)
    result = engine.ask("Where is lead-zinc most favourable?", cell=(4.20, 44.50))
    assert "[M-model]" not in result["answer"] and not result["filters"]["favourability"]


def test_api_passes_the_selected_cell(data):
    llm = FakeLLM([plan_json(favourability=True), "Top [C-cell]."])
    engine = AskEngine(data, llm, LegendIndex(llm, data.legend, cache_dir=Path(tempfile.mkdtemp())), fav=make_fav())
    client = TestClient(create_app(engine))
    r = client.post("/api/ask", json={"question": "Why this score?", "cell": {"lon": 4.2, "lat": 44.5}})
    assert r.status_code == 200 and r.json()["cited"]["C"] == ["cell"]
    assert client.post("/api/ask", json={"question": "Why?", "cell": {"lon": 400, "lat": 0}}).status_code == 422


def test_grouped_citations_are_split_then_checked():
    from geoviewer_ask.engine import validate_citations

    text, cited = validate_citations("Rocks [F-1, F-9; M-model].", {1}, set(), set(), {"M-model"})
    assert text == "Rocks [F-1] [M-model]." and cited["F"] == [1] and cited["M"] == ["model"]


def test_distance_phrase_matches_the_panel():
    from geoviewer_ask.engine import distance_phrase

    assert distance_phrase(1000, 0) == "more than 1 km"
    assert distance_phrase(1000, 0.99) == "less than 0.1 km"
    assert distance_phrase(3000, 0.7) == "about 0.9 km"


def test_plan_parse_reads_fenced_json():
    raw = 'Here is the plan:\n```json\n{"about_map": true, "area": "ardeche", "legend_query": null,\n "sites": {"include": true, "kinds": [], "substances": ["Ba"]}}\n```'
    plan = Plan.parse(raw, "q")
    assert plan.area == "ardeche" and plan.sites["substances"] == ["Ba"] and plan.legend_query is None


def test_every_allowed_value_means_any():
    plan = Plan.parse(json.dumps({"boreholes": {"include": True, "purposes": PURPOSES, "substances": SUBSTANCES, "min_depth": 500}}), "q")
    assert plan.boreholes == {"include": True, "purposes": [], "substances": [], "min_depth": 500.0}


@pytest.mark.parametrize(
    "question, area, kinds, purposes",
    [
        ("Où trouve-t-on de la barytine en Ardèche ?", "ardeche", [], []),
        ("Barite veins in Ardèche", "ardeche", ["occurrence"], []),
        ("Which rocks host the lead-zinc mineralisation around Largentière?", "district", [], ["geology"]),
        ("Quels sites de fluorine trouve-t-on dans le district ?", "district", [], []),
        ("Old mines near Largentière, Ardèche", "district", ["occurrence"], []),
        ("Which boreholes are deeper than 500 m, and why were they drilled?", "district", [], []),
        ("Boreholes drilled for water", "district", [], ["geology"]),
    ],
)
def test_question_rules(question, area, kinds, purposes):
    plan = Plan(
        area="district",
        sites={"include": True, "kinds": ["occurrence"], "substances": []},
        boreholes={"include": True, "purposes": ["geology"], "substances": []},
    )
    plan = apply_question_rules(plan, question)
    assert (plan.area, plan.sites["kinds"], plan.boreholes["purposes"]) == (area, kinds, purposes)


@pytest.mark.parametrize(
    "question, about",
    [
        ("Are there any gold occurrences in Ardèche?", True),
        ("Y a-t-il de l'or en Ardèche ?", True),
        ("Où peux-t'on trouver des silex?", True),
        ("Where is the sandstone?", True),
        ("What is the capital of France?", False),
        ("Is Paris or Lyon bigger?", False),
        ("How is progress going?", False),
    ],
)
def test_map_words_keep_the_question_on_the_map(question, about):
    assert apply_question_rules(Plan(about_map=False), question).about_map is about


def test_substance_filters_need_a_named_substance():
    plan = Plan(boreholes={"include": True, "purposes": [], "substances": ["Pb", "Zn"], "min_depth": 500.0})
    assert apply_question_rules(plan, "Which boreholes are deeper than 500 m, and why were they drilled?").boreholes["substances"] == []
    plan = Plan(boreholes={"include": True, "purposes": [], "substances": ["Pb"]})
    assert apply_question_rules(plan, "Les forages de plus de 500 m au nord, before 1990?").boreholes["substances"] == []
    plan = Plan(sites={"include": True, "kinds": [], "substances": ["Pb"]})
    assert apply_question_rules(plan, "Montre-moi les filons de plomb").sites["substances"] == ["Pb"]


@pytest.mark.parametrize(
    ("question", "holes", "sites"),
    [
        ("Why does the selected cell rank where it does?", False, False),
        ("Which rocks are on the selected cell?", False, False),
        ("List the boreholes near Largentière", True, False),
        ("Combien de forages et de gîtes dans le district ?", True, True),
        ("Show me the old mines", False, True),
    ],
)
def test_unfiltered_lists_need_a_named_kind_of_record(question, holes, sites):
    everything = {"include": True, "purposes": [], "substances": []}
    plan = apply_question_rules(Plan(boreholes=dict(everything), sites={"include": True, "kinds": [], "substances": []}), question)
    assert (plan.boreholes["include"], plan.sites["include"]) == (holes, sites)


def test_filtered_lists_are_kept():
    plan = Plan(boreholes={"include": True, "purposes": ["water"], "substances": []}, sites={"include": True, "kinds": [], "substances": ["Pb"]})
    plan = apply_question_rules(plan, "Water and lead around here?")
    assert plan.boreholes["include"] and plan.sites["include"]


@pytest.mark.parametrize(
    ("question", "listed", "kept"),
    [
        ("Which rocks host the lead-zinc mineralisation around Largentière?", SUBSTANCES, ["Pb", "Zn"]),
        ("Which rocks host the lead-zinc mineralisation around Largentière?", ["Pb", "Zn", "Ag", "Ba"], ["Pb", "Zn"]),
        ("Où trouve-t-on de la barytine en Ardèche ?", ["Ba", "F"], ["Ba"]),
        ("Y a-t-il de l'or près de Largentière ?", ["Au", "As"], ["Au"]),
        ("Lead and silver veins?", ["Pb"], ["Pb", "Ag"]),
        ("Which ore deposits are near Largentière?", ["Pb", "Zn"], ["Pb", "Zn"]),  # names no substance in particular
    ],
)
def test_substance_filters_keep_the_named_substances(question, listed, kept):
    plan = Plan(sites={"include": True, "kinds": [], "substances": list(listed)})
    assert apply_question_rules(plan, question).sites["substances"] == kept


# --- regressions from the audit (docs/review/AUDIT_REPORT.md) -------------------------


@pytest.mark.parametrize(
    ("question", "planned", "kept"),
    [
        ("Where is galena?", ["Pb"], ["Pb"]),
        ("Où trouve-t-on de la galène ?", ["Pb"], ["Pb"]),
        ("Where is sphalerite?", ["Zn"], ["Zn"]),
        ("Où se trouve la blende ?", ["Zn"], ["Zn"]),
        ("Where is baryte?", ["Ba"], ["Ba"]),
        ("Y a-t-il de l'arsénopyrite ?", ["As"], ["As"]),
        ("Où trouve-t-on de l'antimoine ?", ["Sb"], ["Sb"]),
    ],
)
def test_ore_mineral_names_keep_their_substance(question, planned, kept):
    """H1: ore names were in SUBSTANCE_NAMES but not SUBSTANCE_WORDS, so the filter was wiped and no site matched."""
    plan = apply_question_rules(Plan(about_map=False, sites={"include": True, "kinds": [], "substances": list(planned)}), question)
    assert plan.about_map and plan.sites["include"] and plan.sites["substances"] == kept


def test_leading_is_not_lead():
    plan = apply_question_rules(Plan(about_map=False, sites={"include": False, "kinds": [], "substances": ["Pb"]}), "What is the leading cause of flooding?")
    assert not plan.about_map and plan.sites["substances"] == []


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Which boreholes are deeper than 1,500 m or shallower than 50 m?", {"min_depth": 1500.0, "max_depth": 50.0}),
        ("Forages de plus de 1 500,5 m", {"min_depth": 1500.5}),
        ("Forages de plus de 1500,5 m", {"min_depth": 1500.5}),
        ("Boreholes deeper than 1,500.5 m", {"min_depth": 1500.5}),
        ("Forages de moins de 1,5 m", {"max_depth": 1.5}),
        ("Boreholes deeper than 500.5.5 m", {"max_depth": 500.0}),  # not a number: the model's depth stays
    ],
)
def test_depth_numbers_with_separators(question, expected):
    """H4.3: "1,500 m" was read as 1.5 m and "500.5.5 m" raised ValueError."""
    swapped = Plan.parse(plan_json(boreholes={"include": True, "purposes": [], "substances": [], "min_depth": None, "max_depth": 500}), question)
    plan = apply_depth_phrases(swapped, question)
    assert {k: v for k, v in plan.boreholes.items() if k in ("min_depth", "max_depth")} == expected


def test_api_rejects_the_poles_and_reports_unusable_replies(data, tmp_path):
    """H4.1 and H4.2: lat=-90 and a malformed model reply were HTTP 500s."""
    from geoviewer_ask.llm import ModelError

    class BrokenLLM(FakeLLM):
        def chat(self, system, user, schema=None):
            raise ModelError("unexpected chat reply")

    llm = BrokenLLM()
    client = TestClient(create_app(AskEngine(data, llm, LegendIndex(llm, data.legend, cache_dir=tmp_path))))
    assert client.post("/api/ask", json={"question": "Why?", "cell": {"lon": 4.2, "lat": -90.0}}).status_code == 422
    assert client.post("/api/ask", json={"question": "Where is the limestone?"}).status_code == 502


@pytest.mark.parametrize("vectors", [[], [[1.0, 2.0, 3.0]]])
def test_legend_search_rejects_bad_embeddings(data, tmp_path, vectors):
    from geoviewer_ask.llm import ModelError

    llm = FakeLLM()
    index = LegendIndex(llm, data.legend, cache_dir=tmp_path)
    llm.embed = lambda texts: vectors
    with pytest.raises(ModelError):
        index.search("grès", 2)


def test_legend_search_with_a_zero_vector_finds_nothing(data, tmp_path):
    llm = FakeLLM()
    index = LegendIndex(llm, data.legend, cache_dir=tmp_path)
    llm.embed = lambda texts: [[0.0, 0.0]]
    assert index.search("grès", 2) == []


@pytest.mark.parametrize(
    ("raw", "boreholes"),
    [
        (plan_json(boreholes={"include": True, "purposes": [], "substances": [], "min_depth": True, "max_depth": None}), {"include": True, "purposes": [], "substances": []}),
        ('{"about_map": true, "boreholes": {"include": true, "min_depth": NaN}}', None),
        ('{"about_map": true, "boreholes": ["bad"], "sites": {"include": true, "kinds": ["vein"], "substances": []}}', {"include": False, "purposes": [], "substances": []}),
    ],
)
def test_plan_parse_refuses_bad_values(raw, boreholes):
    """M9.1: a boolean depth became 1 m, NaN was accepted, and one malformed field discarded the whole plan."""
    plan = Plan.parse(raw, "q")
    if boreholes is None:  # NaN is not JSON: the whole reply is malformed
        assert plan.legend_query == "q"
    else:
        assert plan.boreholes == boreholes and plan.legend_query is None


def test_plan_parse_skips_braces_in_prose():
    raw = 'I read the question {as a rock question}. Plan:\n```json\n{"about_map": true, "area": "ardeche", "legend_query": "granite"}\n```'
    plan = Plan.parse(raw, "q")
    assert plan.area == "ardeche" and plan.legend_query == "granite"


@pytest.mark.parametrize(
    ("planned", "question", "area"),
    [
        ("district", "Lead near Largentière in Ardèche?", "district"),
        ("ardeche", "Lead near Largentière in Ardèche?", "district"),
        ("district", "Lead across the whole of Ardèche, not just near Largentière?", "ardeche"),
    ],
)
def test_area_does_not_depend_on_the_plan_when_the_question_settles_it(planned, question, area):
    """M9.2: with both names, the area used to follow whatever the model planned."""
    assert apply_question_rules(Plan(area=planned), question).area == area


def test_a_refusal_carries_no_favourability_notes(data, tmp_path):
    """M9.3."""
    llm = FakeLLM([plan_json(about_map=False, favourability=True)])
    engine = AskEngine(data, llm, LegendIndex(llm, data.legend, cache_dir=tmp_path), fav=make_fav())
    result = engine.ask("What is the capital of France?")
    assert result["notes"] == [] and not result["filters"]["favourability"]


def test_favourability_without_a_legend_query_skips_the_legend_search(data, tmp_path):
    """M9.4: the search ran and its result was thrown away."""
    llm = FakeLLM()
    engine = AskEngine(data, llm, LegendIndex(llm, data.legend, cache_dir=tmp_path), fav=make_fav())
    searched = []
    engine.index.search = lambda q, k: searched.append(q) or []
    engine.gather("Where is lead-zinc most favourable?", Plan(favourability=True))
    assert searched == []


def test_a_cell_formation_outside_the_ranked_list_gets_its_legend_text(data):
    """M9.5: [F-2] was cited for the cell without its legend text, so the model could not name the rock."""
    engine = AskEngine(data, FakeLLM(), LegendIndex(FakeLLM(), data.legend, cache_dir=Path(tempfile.mkdtemp())), fav=make_fav())
    cell = engine.fav.cell_at(4.40, 44.50)
    lines, codes = engine.favourability_lines(Plan(favourability=True), cell)
    assert 2 in codes and any(line.startswith("[F-2] j1: Calcaires du Lias") for line in lines)


@pytest.mark.parametrize(
    ("raw", "text", "formations"),
    [
        ("Sandstone [F-1 (grès)] and [F-99 (ghost)].", "Sandstone [F-1] and.", [1]),
        ("Sandstone F-1, not F-99.", "Sandstone [F-1], not.", [1]),
        ("Rocks: grès, [F-99].", "Rocks: grès.", []),
        ("Rocks ([F-99]) here.", "Rocks here.", []),
        ("None are deeper [B-].", "None are deeper.", []),
    ],
)
def test_annotated_and_bare_tags_are_checked_and_leftovers_tidied(raw, text, formations):
    """M9.6 and L5."""
    got, cited = validate_citations(raw, {1}, set(), set())
    assert (got, cited["F"]) == (text, formations)


def test_top_share_never_negative():
    """L4: a score above the top quantile gave -0.001."""
    assert make_fav().top_share(1.5) == 0.0

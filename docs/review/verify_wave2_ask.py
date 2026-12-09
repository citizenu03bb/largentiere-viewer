#!/usr/bin/env python3
"""Deterministic Wave 2 verification script for ask/ findings.

Run strictly offline and read-only from ask/:
    PYTHONDONTWRITEBYTECODE=1 uv run --offline python ../docs/review/verify_wave2_ask.py

Outputs:
    docs/review/artifacts/m4_wave2_ask.json
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
import tempfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from geoviewer_ask.engine import (
    CITATION,
    PURPOSE_WORDS,
    AskEngine,
    LegendIndex,
    Plan,
    apply_question_rules,
    validate_citations,
)
from geoviewer_ask.favourability import Favourability
from geoviewer_ask.mapdata import MapData
from geoviewer_ask.server import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_DATA = REPO_ROOT / "web" / "public" / "data"
ARTIFACTS = REPO_ROOT / "docs" / "review" / "artifacts"
OUT_JSON = ARTIFACTS / "m4_wave2_ask.json"


class StubLLM:
    model = "stub-model"
    embed_model = "stub-embed"

    def __init__(self, query_vec_mode: str = "ok") -> None:
        self.query_vec_mode = query_vec_mode

    def chat(self, system: str, user: str, schema: dict | None = None) -> str:
        if schema is not None:
            return json.dumps(
                {
                    "about_map": True,
                    "area": "district",
                    "legend_query": "trias",
                    "boreholes": {"include": False, "purposes": [], "substances": []},
                    "sites": {"include": False, "kinds": [], "substances": []},
                    "favourability": False,
                }
            )
        return "Stub answer."

    def embed(self, texts: list[str]) -> list[list[float]]:
        # Index build embeds all legend entries; search embeds 1 query string.
        if len(texts) > 1:
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]
        if self.query_vec_mode == "empty":
            return []
        if self.query_vec_mode == "mismatch":
            return [[1.0, 2.0]]
        return [[1.0, 0.0, 0.0, 0.0]]


def check_substance_and_purpose_rules() -> dict:
    wipes = {}
    cases = [
        ("baryte", "Où trouve-t-on de la baryte ?", ["Ba"]),
        ("arsenopyrite", "Où trouve-t-on de l'arsénopyrite ?", ["As"]),
        ("antimoine", "Où trouve-t-on de l'antimoine ?", ["Sb"]),
    ]
    for key, q, init_subs in cases:
        p = Plan(
            about_map=True,
            area="district",
            legend_query=None,
            boreholes={"include": False, "purposes": [], "substances": []},
            sites={"include": True, "kinds": [], "substances": list(init_subs)},
            favourability=False,
        )
        out = apply_question_rules(p, q)
        wipes[key] = {
            "question": q,
            "initial_substances": init_subs,
            "resulting_substances": out.sites["substances"],
            "resulting_sites_include": out.sites["include"],
        }
        assert out.sites["substances"] == [] and out.sites["include"] is False

    # False positive: "leading" matches "lead" (no \b in SUBSTANCE_WORDS / SUBSTANCE_NAMES["Pb"])
    p_lead = Plan(
        about_map=False,
        area="district",
        legend_query=None,
        boreholes={"include": False, "purposes": [], "substances": []},
        sites={"include": True, "kinds": [], "substances": ["Pb"]},
        favourability=False,
    )
    out_lead = apply_question_rules(p_lead, "What is the leading cause of flooding?")
    assert out_lead.about_map is True and out_lead.sites["substances"] == ["Pb"]

    # PURPOSE_WORDS \beau must NOT match "beaucoup" or "plateau"
    beaucoup_match = bool(PURPOSE_WORDS.search("Y a-t-il beaucoup de sondages sur le plateau ?"))
    assert beaucoup_match is False

    return {
        "substance_wipes": wipes,
        "leading_false_match": {
            "about_map": out_lead.about_map,
            "sites_substances": out_lead.sites["substances"],
        },
        "purpose_eau_matches_beaucoup_plateau": beaucoup_match,
    }


def check_legend_search_http500() -> dict:
    data = MapData.load(WEB_DATA)
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for mode in ("empty", "mismatch"):
            llm = StubLLM(query_vec_mode=mode)
            idx = LegendIndex(llm, data.legend, cache_dir=tmp_path / mode)
            engine = AskEngine(data, llm, index=idx, fav=None)
            client = TestClient(create_app(engine), raise_server_exceptions=False)
            resp = client.post("/api/ask", json={"question": "Show sandstone formations"})
            results[mode] = {"status_code": resp.status_code}
            assert resp.status_code == 500
    return results


def check_citations_and_borehole_ids() -> dict:
    cleaned, cited = validate_citations(
        "Found in [F-209], [F-207], [F-999].",
        formations={209, 207},
        holes=set(),
        sites=set(),
    )
    assert cleaned == "Found in [F-209], [F-207],."
    assert cited["F"] == [209, 207]

    # Check boreholes.json IDs against CITATION
    boreholes = json.loads((WEB_DATA / "boreholes.json").read_text())
    unmatched = [b["id"] for b in boreholes if not CITATION.fullmatch(f"[B-{b['id']}]")]
    assert len(boreholes) == 347 and unmatched == []

    # Check compare.json if present (read-only)
    compare_path = REPO_ROOT / "ask" / ".cache" / "compare.json"
    compare_comma_dot = []
    if compare_path.exists():
        raw_txt = compare_path.read_text()
        if ",." in raw_txt:
            for item in json.loads(raw_txt):
                ans = item.get("answer", "")
                if ",." in ans:
                    compare_comma_dot.append({"question": item.get("question"), "snippet": ans[:180]})

    return {
        "validate_citations_comma_dot": cleaned,
        "boreholes_total": len(boreholes),
        "boreholes_unmatched_citation_regex": len(unmatched),
        "compare_json_comma_dot_examples": compare_comma_dot[:5],
    }


def check_favourability_top_share_and_9_vs_8() -> dict:
    fav = Favourability.load(WEB_DATA)
    assert fav is not None
    ts_one = fav.top_share(1.0)
    assert abs(ts_one - (-0.0009999999999998899)) < 1e-12

    # Check all on-map quantized pixels in evidence.png
    ev = fav.evidence
    on_map = ev[..., 0] > 0
    wts = fav.meta["weights"]
    trias = (ev[..., 0] == 255).astype(np.float64)
    contact = ev[..., 1].astype(np.float64) / 255.0
    faults = ev[..., 2].astype(np.float64) / 255.0
    scores = wts["host"] * trias + wts["contact"] * contact + wts["faults"] * faults
    max_quantized_score = float(scores[on_map].max())
    max_quantile = float(fav.meta["score_quantiles"][-1])
    neg_pixels = int(sum(1 for s in np.unique(scores[on_map]) if fav.top_share(float(s)) < 0))
    assert max_quantized_score < max_quantile
    assert neg_pixels == 0

    # Check 9 vs 8 in favourability.json and AskEngine.favourability_lines
    sites_on_trias = fav.meta["test"]["sites_on_trias"]
    within_trias_auc = fav.meta["test"]["within_trias_auc"]
    data = MapData.load(WEB_DATA)
    with tempfile.TemporaryDirectory() as tmp:
        llm = StubLLM()
        idx = LegendIndex(llm, data.legend, cache_dir=Path(tmp))
        engine = AskEngine(data, llm, index=idx, fav=fav)
        lines, _ = engine.favourability_lines(
            Plan(
                about_map=True,
                area="district",
                legend_query=None,
                boreholes={"include": False, "purposes": [], "substances": []},
                sites={"include": False, "kinds": [], "substances": []},
                favourability=True,
            ),
            None,
        )
    model_line = lines[1]
    assert sites_on_trias == 9
    assert f"the {sites_on_trias} known deposits" in model_line

    return {
        "top_share_at_1_0": ts_one,
        "max_quantized_score": round(max_quantized_score, 6),
        "max_score_quantile": max_quantile,
        "negative_top_share_unique_scores": neg_pixels,
        "favourability_json_sites_on_trias": sites_on_trias,
        "favourability_json_within_trias_auc": within_trias_auc,
        "engine_model_line_excerpt": model_line,
    }


def main() -> None:
    out = {
        "substance_and_purpose_rules": check_substance_and_purpose_rules(),
        "legend_search_http500": check_legend_search_http500(),
        "citations_and_boreholes": check_citations_and_borehole_ids(),
        "favourability_top_share_and_9_vs_8": check_favourability_top_share_and_9_vs_8(),
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== WAVE 2 ASK VERIFICATION ===")
    for k, v in out["substance_and_purpose_rules"]["substance_wipes"].items():
        print(f"Substance wipe ({k}): {v['initial_substances']} -> {v['resulting_substances']} (include={v['resulting_sites_include']})")
    print(f"False positive 'leading' -> {out['substance_and_purpose_rules']['leading_false_match']}")
    print(f"PURPOSE_WORDS \\beau false match ('beaucoup'/'plateau'): {out['substance_and_purpose_rules']['purpose_eau_matches_beaucoup_plateau']}")
    print(f"LegendIndex.search HTTP 500: empty={out['legend_search_http500']['empty']}, mismatch={out['legend_search_http500']['mismatch']}")
    print(f"validate_citations comma-dot: {out['citations_and_boreholes']['validate_citations_comma_dot']!r}")
    print(f"Borehole IDs matching CITATION: {out['citations_and_boreholes']['boreholes_total']}/{out['citations_and_boreholes']['boreholes_total']}")
    print(f"Favourability.top_share(1.0): {out['favourability_top_share_and_9_vs_8']['top_share_at_1_0']}")
    print(f"sites_on_trias={out['favourability_top_share_and_9_vs_8']['favourability_json_sites_on_trias']} vs within_trias_auc={out['favourability_top_share_and_9_vs_8']['favourability_json_within_trias_auc']}")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()

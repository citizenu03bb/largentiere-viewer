import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, box

from geoviewer_pipeline.prospectivity import (
    CLASS_CODES,
    WEIGHTS,
    Grid,
    build_evidence,
    compare,
    contact_mask,
    distance_to,
    linear_decay,
    rock_class,
    success_auc,
)


@pytest.mark.parametrize(
    ("description", "notation", "expected"),
    [
        ("Formation bariolée - Keuper", "t6b", "trias"),
        ("Ensemble gréseux inférieur : argiles, grès, conglomérat (Trias moyen)", "t3-4", "trias"),
        ("Calcaires gréseux, formation arkosique (Rhétien)", "t7", "trias"),  # caught by its notation
        ("Calcaires à entroques ( Bajocien sup., Bathonien inf.)", "j2s-3i", "cover"),
        ("Dolomies : dolomitisation complète des calcaires j6s", "j6sD", "cover"),
        ("Calcaires à Rudistes - Faciès urgoniens (Barrémien supérieur)", "n4bU", "cover"),
        ("Gneiss oeillés - Série ardéchoise - Unité inférieure des gneiss", "æo(A)", "basement"),
        ("Dôme migmatitique du Velay - Granite calco-alcalin à biotite hétérogène", "Mã3", "basement"),
        ("Série flyschoïde gréso-pélitique (Cambro-ordovicien)", "k-o2", "basement"),
        ("Conglomérats, grès, psammites, schistes, charbon - Stéphanien moyen", "h5b5", "basement"),
        ("Cordons littoraux récents : sables (Quaternaire récent)", "Mz2-3", None),  # `M` is not migmatite here
        ("Formations quaternaires : nepheline-basalt", "Nâ(1)", None),
        ("Marnes et calcaires (Oligocène)", "gMC", None),
        (None, None, None),
    ],
)
def test_rock_class(description, notation, expected):
    assert rock_class(description, notation) == expected


def test_grid_cells_and_transform():
    grid = Grid.around((1000.0, 2000.0, 1550.0, 2420.0), cell=100.0)
    assert (grid.x0, grid.y0, grid.shape) == (1000.0, 2500.0, (5, 6))
    row, col = grid.cell_of(np.array([1050.0, 1549.0]), np.array([2499.0, 2001.0]))
    assert row.tolist() == [0, 4] and col.tolist() == [0, 5]


def test_distance_and_decay():
    mask = np.zeros((1, 6), bool)
    mask[0, 0] = True
    d = distance_to(mask, 100.0)
    assert d[0].tolist() == [0, 100, 200, 300, 400, 500]
    assert linear_decay(d, 300.0)[0].tolist() == pytest.approx([1, 2 / 3, 1 / 3, 0, 0, 0])
    assert np.isinf(distance_to(np.zeros((2, 2), bool), 100.0)).all()


def test_contact_is_basement_touching_cover():
    b, t, c, o = (CLASS_CODES["basement"], CLASS_CODES["trias"], CLASS_CODES["cover"], 0)
    classes = np.array([[b, b, t, t], [b, b, o, o], [b, b, b, c]])
    assert contact_mask(classes).astype(int).tolist() == [[0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]


def test_build_evidence_on_a_toy_map():
    # basement on the west half, Trias on the east half, one N-S fault 50 m into the Trias
    units = gpd.GeoDataFrame(
        {"rock": ["basement", "trias"]}, geometry=[box(0, 0, 500, 300), box(500, 0, 1000, 300)], crs=2154
    )
    faults = gpd.GeoDataFrame(geometry=[LineString([(550, 0), (550, 300)])], crs=2154)
    grid = Grid.around((0, 0, 1000, 300), cell=100.0)
    ev = build_evidence(units, faults, grid)
    assert ev.on_map.all()
    assert ev.host[0].tolist() == [0] * 5 + [1] * 5
    assert ev.contact[0, 4] == 1.0 and ev.contact[0, 0] < 1.0
    assert ev.faults[0, 5] == 1.0 and ev.faults[0, 9] == pytest.approx(0.6)
    score = ev.score()
    assert score[0, 5] == pytest.approx(WEIGHTS["host"] + WEIGHTS["contact"] * ev.contact[0, 5] + WEIGHTS["faults"])
    assert score.max() <= sum(WEIGHTS.values()) + 1e-6


def test_weights_are_the_ones_written_down():
    # Changing these is a change of model: record it in doc 55 first.
    assert WEIGHTS == {"host": 0.5, "contact": 0.3, "faults": 0.2}


def test_success_auc_counts_area_below_and_half_the_ties():
    score = np.array([[0.0, 0.0, 1.0, 2.0]])
    on_map = np.ones_like(score, bool)
    auc = success_auc(score, on_map, np.array([0, 0]), np.array([3, 0]))
    # top cell: 3 of 4 cells below plus half of itself; bottom cell: half of the 2 tied
    assert auc.tolist() == pytest.approx([3.5 / 4, 1 / 4])


def test_success_auc_ignores_cells_off_the_map():
    score = np.array([[5.0, 1.0, 0.0]])
    on_map = np.array([[False, True, True]])
    assert success_auc(score, on_map, np.array([0]), np.array([1]))[0] == pytest.approx(0.75)


def test_compare_flags_a_clear_win_only():
    better = compare(np.full(9, 0.9), np.full(9, 0.8))
    assert better["model_beats_baseline"] and better["difference"] == pytest.approx(0.1)
    mixed = compare(np.array([0.9, 0.1, 0.9, 0.1]), np.array([0.5, 0.5, 0.5, 0.5]))
    assert not mixed["model_beats_baseline"]


def test_class_image_paints_top_shares_and_leaves_the_rest_clear():
    from geoviewer_pipeline.prospectivity import (
        WEB_CLASSES,
        Evidence,
        class_image,
        class_thresholds,
        evidence_image,
        evidence_score,
    )

    # 10 x 10 cells on the map: Trias everywhere, contact membership rising 1..100 / 100
    contact = np.linspace(0.01, 1.0, 100, dtype="float32").reshape(10, 10)
    on_map = np.ones((10, 10), bool)
    ev = Evidence(
        grid=Grid(0, 1000, 10, 10, 100.0),
        on_map=on_map,
        host=np.ones((10, 10), "float32"),
        contact=contact,
        faults=np.zeros((10, 10), "float32"),
    )
    evidence = evidence_image(ev, on_map)
    score = evidence_score(evidence)
    thresholds = class_thresholds(score, on_map)
    assert thresholds == sorted(thresholds, reverse=True)
    rgba = class_image(evidence, thresholds)
    painted = rgba[..., 3] > 0
    assert 0 < painted.sum() <= 12  # about the top 10% of the area
    assert tuple(rgba.reshape(-1, 4)[-1, :3]) == WEB_CLASSES[0][2]  # best cell in the top class
    # hidden cells (R == 0) stay clear
    hidden = evidence_image(ev, np.zeros_like(on_map))
    assert class_image(hidden, thresholds)[..., 3].sum() == 0
    # a score of 0 is never painted, even when a threshold is 0
    zero = np.zeros((2, 2, 4), np.uint8)
    zero[..., 0] = 128  # on the map, nothing else
    zero[..., 3] = 255
    assert class_image(zero, [0.0, 0.0, 0.0])[..., 3].sum() == 0


def test_class_image_matches_the_class_the_app_reports_for_every_pixel():
    from geoviewer_pipeline.prospectivity import WEB_CLASSES, class_image, class_thresholds, evidence_score

    rng = np.random.default_rng(0)
    evidence = np.zeros((60, 80, 4), np.uint8)
    evidence[..., 0] = rng.choice([0, 128, 255], size=(60, 80))
    evidence[..., 1] = rng.integers(0, 256, size=(60, 80))
    evidence[..., 2] = rng.integers(0, 256, size=(60, 80))
    evidence[..., 3] = 255
    score = evidence_score(evidence)
    on = evidence[..., 0] != 0
    thresholds = class_thresholds(score, on)
    rgba = class_image(evidence, thresholds)
    # web/src/favourability.ts cellAt: first class with score >= min_score and score > 0
    mismatches = 0
    for y in range(60):
        for x in range(80):
            expected = None
            if on[y, x]:
                for t, (_, _, color) in zip(thresholds, WEB_CLASSES):
                    if score[y, x] >= t and score[y, x] > 0:
                        expected = color
                        break
            got = tuple(rgba[y, x, :3]) if rgba[y, x, 3] else None
            mismatches += got != expected
    assert mismatches == 0
    assert (rgba[..., 3] > 0).any()


def test_spatial_clusters_link_chains_and_keep_distant_points_apart():
    from geoviewer_pipeline.prospectivity import spatial_clusters

    xy = np.array(
        [
            [0.0, 0.0],  # chain: 4 km steps, 0 and 8000 are 8 km apart but linked through 4000
            [50000.0, 0.0],  # far from the chain
            [4000.0, 0.0],
            [8000.0, 0.0],
            [14000.0, 0.0],  # 6 km from 8000: its own cluster
            [50000.0, 3000.0],  # joins the second cluster
        ]
    )
    assert spatial_clusters(xy).tolist() == [0, 1, 0, 0, 2, 1]
    assert spatial_clusters(xy, radius=7000.0).tolist() == [0, 1, 0, 0, 0, 1]
    assert spatial_clusters(np.empty((0, 2))).tolist() == []


def test_cluster_compare_with_one_cluster_per_site_and_by_hand():
    from geoviewer_pipeline.prospectivity import cluster_compare

    model = np.array([0.9, 0.8, 0.7, 0.95, 0.85])
    base = np.array([0.5, 0.4, 0.6, 0.5, 0.5])
    out = cluster_compare(model, base, np.arange(5), n_boot=2000)
    assert out["clusters"] == 5 and out["cluster_sizes"] == [1] * 5
    mean_diff = (model - base).mean()
    assert out["ci90"][0] < mean_diff < out["ci90"][1]
    assert out["model_beats_baseline"]  # every site beats its baseline

    # three clusters {0,1}, {2}, {3,4}: leave-one-out differences by hand
    clusters = np.array([0, 0, 1, 2, 2])
    out = cluster_compare(model, base, clusters, n_boot=500)
    assert out["cluster_sizes"] == [2, 1, 2]
    left_out = [
        model[[2, 3, 4]].mean() - base[[2, 3, 4]].mean(),
        model[[0, 1, 3, 4]].mean() - base[[0, 1, 3, 4]].mean(),
        model[[0, 1, 2]].mean() - base[[0, 1, 2]].mean(),
    ]
    assert out["leave_one_cluster_out_difference"] == pytest.approx([min(left_out), max(left_out)])


def test_evidence_image_packs_layers_for_the_browser():
    from geoviewer_pipeline.prospectivity import Evidence, evidence_image

    grid = Grid(0, 300, 3, 1, 100.0)
    ev = Evidence(
        grid=grid,
        on_map=np.ones((1, 3), bool),
        host=np.array([[1, 0, 0]], "float32"),
        contact=np.array([[1.0, 0.5, 0.0]], "float32"),
        faults=np.array([[0.0, 0.2, 1.0]], "float32"),
    )
    rgba = evidence_image(ev, np.array([[True, True, False]]))
    assert rgba[0].tolist() == [[255, 255, 0, 255], [128, 128, 51, 255], [0, 0, 0, 255]]


def test_web_mercator_bounds_cover_the_source_area():
    from geoviewer_pipeline.prospectivity import to_web_mercator

    # a 2 km square near Largentière in Lambert-93
    grid = Grid(800000.0, 6390000.0, 20, 20, 100.0)
    img = np.full((20, 20, 4), 255, np.uint8)
    out, (west, south, east, north) = to_web_mercator({"a": img}, grid, (800000.0, 6388000.0, 802000.0, 6390000.0))
    assert 4.0 < west < east < 4.6 and 44.3 < south < north < 44.8
    assert out["a"].shape[0] == 4 and out["a"][3].max() == 255


def test_formation_stats_rank_formations_by_top_share():
    from geoviewer_pipeline.prospectivity import formation_stats

    score = np.array([[0.9] * 30 + [0.1] * 30 + [0.5] * 5], "float32")
    codes = np.array([[7] * 30 + [8] * 30 + [9] * 5])
    rows = formation_stats(score, codes, np.ones_like(codes, bool), [0.8, 0.4, 0.05])
    assert [r["legend_code"] for r in rows] == [7, 8]  # 9 is too small to report
    assert rows[0]["share_top1"] == 1.0 and rows[1]["share_top3"] == 0.0 and rows[1]["share_top10"] == 1.0


# ---- the built data (skipped when the pipeline has not been run) ----------------------------

ROOT = Path(__file__).resolve().parents[2]
PROSPECTIVITY = ROOT / "data/derived/prospectivity.json"
WEB_DATA = ROOT / "web/public/data"
have_built = PROSPECTIVITY.exists() and (WEB_DATA / "favourability.png").exists() and (WEB_DATA / "evidence.png").exists()


@pytest.mark.skipif(not have_built, reason="run `prospectivity` first")
def test_favourability_png_is_the_class_of_every_evidence_pixel():
    import rasterio

    from geoviewer_pipeline.prospectivity import class_image, class_thresholds, evidence_score

    def read(name):
        with rasterio.open(WEB_DATA / name) as src:
            return np.moveaxis(src.read(), 0, -1)

    evidence, fav = read("evidence.png"), read("favourability.png")
    assert evidence.shape == fav.shape and evidence.shape[-1] == 4
    # thresholds from the shipped metadata, so this checks the image against what the app reads
    meta = json.loads((WEB_DATA / "favourability.json").read_text())
    thresholds = [c["min_score"] for c in meta["classes"]]
    expected = class_image(evidence, thresholds)
    differs = (expected != fav).any(axis=-1)
    assert differs.sum() == 0
    assert (fav[..., 3] > 0).any() and evidence_score(evidence).max() > 0
    assert class_thresholds(evidence_score(evidence), evidence[..., 0] != 0)  # callable on real data


@pytest.mark.skipif(not have_built, reason="run `prospectivity` first")
def test_built_report_has_clustered_checks_and_the_eight_cell_count():
    report = json.loads(PROSPECTIVITY.read_text())
    post_hoc = report["post_hoc"]
    assert post_hoc["sites_in_trias_cells"] == 8
    assert report["tests"]["A_on_trias"]["sites"] == 9
    clustered = post_hoc["clustered_5km"]
    assert set(clustered) >= {"A_on_trias", "B_within_250m", "A_without_off_raster_sites", "within_trias"}
    b = clustered["B_within_250m"]
    assert b["clusters"] == 8
    assert b["ci90"] == pytest.approx([0.0697, 0.3619], abs=1e-3)
    w = clustered["within_trias"]
    assert w["clusters"] == 4 and w["cluster_sizes"] == [1, 4, 1, 2]
    assert w["p_difference_le_0"] == pytest.approx(0.0036, abs=1e-3)
    assert clustered["A_on_trias"]["cluster_sizes"] == [1, 4, 1, 1, 2]
    (off,) = post_hoc["off_raster_sites"]
    assert off["dept"] == "030"
    assert off["x"] == pytest.approx(745111.3, abs=1) and off["y"] == pytest.approx(6306649.1, abs=1)
    assert report["source"] and report["licence"]


@pytest.mark.skipif(not (WEB_DATA / "favourability.json").exists(), reason="run `prospectivity` first")
def test_built_favourability_json_carries_cell_count_source_and_licence():
    meta = json.loads((WEB_DATA / "favourability.json").read_text())
    assert meta["test"]["sites_in_trias_cells"] == 8
    assert meta["test"]["sites_on_trias"] == 9
    assert len(meta["test"]["within_trias_auc_ci90_clustered"]) == 2 and meta["test"]["within_trias_clusters"] == 4
    assert meta["source"] and meta["licence"]

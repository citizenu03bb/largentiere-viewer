import pytest

from geoviewer_pipeline.boreholes import SNAPSHOT, build_boreholes, normalise, purpose, substances, wfs_url


def feature(**props):
    base = {
        "bss_id": "BSS0TEST",
        "reference": "08651X0005/MINES",
        "longitude": "4.32741393",
        "latitude": "44.57511498",
        "prof_atteinte": "163.00",
        "zsol": "",
        "z_bdalti": "412",
        "nature": "SONDAGE",
        "recherche": "PLOMB,ZINC,ARGENT.",
        "confidentialite": "Public",
        "log_geol_valide": "Absent",
        "coupe_geologique": "Presente",
    }
    base.update(props)
    return {"type": "Feature", "properties": base}


def test_normalise_uses_bdalti_when_zsol_missing():
    r = normalise(feature())
    assert r["collar_z"] == 412 and r["collar_z_source"] == "bdalti"
    assert r["depth"] == 163.0
    assert r["purpose"] == "metals" and r["substances"] == ["Pb", "Zn", "Ag"]
    assert r["has_log"] is True
    assert r["fiche"].endswith("id=08651X0005/MINES")


def test_normalise_prefers_surveyed_zsol():
    r = normalise(feature(zsol="398.5"))
    assert r["collar_z"] == 398.5 and r["collar_z_source"] == "zsol"


def test_normalise_drops_unusable_holes():
    assert normalise(feature(prof_atteinte="")) is None
    assert normalise(feature(prof_atteinte="0")) is None
    assert normalise(feature(zsol="", z_bdalti="")) is None
    assert normalise(feature(confidentialite="Confidentiel")) is None


def test_purpose_classification():
    assert purpose({"exploitation": "EAU-MINERALE."}) == "water"
    assert purpose({"recherche": "GEOTHERMIE."}) == "geothermal"
    assert purpose({"reconnaissance": "GEOTECHNIQUE."}) == "geotechnical"
    assert purpose({}) == "other"


def test_substances_only_from_research_field():
    assert substances({"recherche": "ARGENT,PLOMB,ZINC."}) == ["Pb", "Zn", "Ag"]
    assert substances({"recherche": "EAU."}) == []


def test_wfs_url_has_bbox_and_geojson():
    url = wfs_url((44.4, 4.1, 44.7, 4.5))
    assert "OUTPUTFORMAT=geojson" in url
    assert "BBOX=44.4%2C4.1%2C44.7%2C4.5%2Curn" in url


def test_download_geojson_retries_then_reports_what_came_back(tmp_path):
    import pytest

    from geoviewer_pipeline.boreholes import download_geojson

    good = tmp_path / "ok.geojson"
    good.write_text('{"type": "FeatureCollection", "features": []}')
    assert download_geojson(good.as_uri(), attempts=1, wait_s=0).startswith(b"{")

    bad = tmp_path / "error.html"
    bad.write_text("<html>Service unavailable</html>")
    with pytest.raises(SystemExit, match="after 2 attempts.*Service unavailable"):
        download_geojson(bad.as_uri(), attempts=2, wait_s=0)


@pytest.mark.parametrize("sentinel", ["-999", "-9999", "-99999", "-999.0", "-999,0"])
def test_zsol_sentinel_falls_back_to_bdalti(sentinel):
    r = normalise(feature(zsol=sentinel, z_bdalti="312.4"))
    assert r["collar_z"] == 312.4 and r["collar_z_source"] == "bdalti"


def test_zsol_sentinel_without_bdalti_is_dropped():
    assert normalise(feature(zsol="-999", z_bdalti="")) is None
    assert normalise(feature(zsol="-999")) is not None  # the helper's z_bdalti "412" still saves it
    assert normalise(feature(zsol="-999", z_bdalti="-999")) is None


def test_nan_elevation_counts_as_missing():
    assert normalise(feature(zsol="nan", z_bdalti="")) is None


def test_genuine_negative_or_zero_elevation_is_kept():
    assert normalise(feature(zsol="0"))["collar_z"] == 0
    assert normalise(feature(zsol="-5"))["collar_z"] == -5


@pytest.mark.skipif(not SNAPSHOT.exists(), reason="BSS snapshot absent")
def test_snapshot_has_no_collar_below_sea_level():
    holes = build_boreholes(SNAPSHOT)
    assert holes
    assert [h["id"] for h in holes if h["collar_z"] < 0] == []

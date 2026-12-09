"""Boreholes from BRGM's Banque du sous-sol (BSS), via its public WFS.

`fetch-boreholes` downloads the raw GeoJSON for a bounding box into
data/snapshots/, which is committed: BRGM's firewall rejects requests from
GitHub's runners, so the Pages build works from this snapshot. The file
carries the date it was retrieved, for the BRGM credit.
`build_boreholes` keeps holes with a known depth and collar elevation and
normalises the fields the web app needs. A sentinel such as zsol = -999 counts
as missing, so the collar falls back to the BD ALTI elevation (z_bdalti);
the 5 such holes in the district have no z_bdalti either, so they are left out.

Coordinates are BRGM's longitude/latitude properties rounded to 6 decimals
(about 0.1 m); the WFS geometry itself is rounded to 5. A few holes drilled
side by side share a position at that precision (BSS001ZVUP/UR, BSS002ARET/EU,
BSS002ARFJ/FK): they are distinct holes and both are kept. The WFS has no dip or
azimuth, so an inclined hole (BSS002ARLV) is drawn vertical like the others.

The WFS gives each hole's collar, depth reached and purpose, not its
downhole rock log, so holes are drawn as straight vertical traces.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WFS_URL = "https://geoservices.brgm.fr/geologie"
WFS_LAYER = "ms:BSS_TOTAL_SANS_LABEL"
# Largentière district, about 12 km around the town: (min_lat, min_lon, max_lat, max_lon)
DISTRICT_BBOX = (44.44, 4.14, 44.66, 4.46)
SNAPSHOT = ROOT / "data/snapshots/bss_largentiere.geojson"
FICHE_URL = "https://ficheinfoterre.brgm.fr/InfoterreFiche/ficheBss.action?id={}"

PURPOSES = {
    "metals": ("PLOMB", "ZINC", "ARGENT", "FER", "MINERAI", "ESPECES-MINERALES", "BARYTINE", "FLUORINE", "CUIVRE", "OR."),
    "water": ("EAU",),
    "geothermal": ("GEOTHERMIE",),
    "geotechnical": ("GEOTECHNIQUE",),
    "geology": ("GEOLOGIE",),
}


def wfs_url(bbox: tuple[float, float, float, float] = DISTRICT_BBOX) -> str:
    params = {
        "SERVICE": "WFS",
        "VERSION": "2.0.0",
        "REQUEST": "GetFeature",
        "TYPENAMES": WFS_LAYER,
        "BBOX": ",".join(str(v) for v in bbox) + ",urn:ogc:def:crs:EPSG::4326",
        "OUTPUTFORMAT": "geojson",
    }
    return f"{WFS_URL}?{urllib.parse.urlencode(params)}"


# BSS fills unknown numbers with these instead of leaving them empty (5 collars in the
# district read zsol = -999, which put them 1 km below sea level).
MISSING_SENTINELS = {-999.0, -9999.0, -99999.0}


def _number(value: object) -> float | None:
    if value in (None, ""):
        return None
    try:
        x = float(str(value).replace(",", "."))
    except ValueError:
        return None
    return None if x in MISSING_SENTINELS or x != x else x  # x != x: NaN


def purpose(props: dict) -> str:
    """Classify why a hole was drilled from its research/use fields."""
    text = " ".join(str(props.get(k) or "") for k in ("recherche", "reconnaissance", "exploitation", "utilisation")).upper()
    for name, words in PURPOSES.items():
        if any(w in text for w in words):
            return name
    return "other"


def substances(props: dict) -> list[str]:
    text = str(props.get("recherche") or "").upper()
    labels = {"PLOMB": "Pb", "ZINC": "Zn", "ARGENT": "Ag", "FER": "Fe", "BARYTINE": "Ba", "FLUORINE": "F", "CUIVRE": "Cu"}
    return [label for word, label in labels.items() if word in text]


def normalise(feature: dict) -> dict | None:
    """Return the web record for one BSS feature, or None if unusable."""
    p = feature.get("properties") or {}
    depth = _number(p.get("prof_atteinte"))
    collar = _number(p.get("zsol"))
    collar_source = "zsol"
    if collar is None:
        collar, collar_source = _number(p.get("z_bdalti")), "bdalti"
    lon, lat = _number(p.get("longitude")), _number(p.get("latitude"))
    if depth is None or depth <= 0 or collar is None or lon is None or lat is None:
        return None
    if p.get("confidentialite") not in (None, "", "Public"):
        return None
    reference = p.get("reference") or ""
    return {
        "id": p.get("bss_id") or reference,
        "reference": reference,
        "lon": round(lon, 6),
        "lat": round(lat, 6),
        "collar_z": collar,
        "collar_z_source": collar_source,
        "depth": depth,
        "nature": p.get("nature") or "",
        "purpose": purpose(p),
        "substances": substances(p),
        "place": (p.get("lieu_dit") or "").strip(),
        "commune": p.get("nom_commune") or "",
        "date": p.get("date_realisation") or "",
        "has_log": p.get("log_geol_valide") == "Present" or p.get("coupe_geologique") == "Presente",
        "inclined": "INCLINE" in (p.get("nature") or ""),
        "fiche": FICHE_URL.format(urllib.parse.quote(reference, safe="/")) if reference else "",
    }


def build_boreholes(raw_geojson: Path) -> list[dict]:
    features = json.loads(raw_geojson.read_text())["features"]
    records = [r for r in (normalise(f) for f in features) if r]
    return sorted(records, key=lambda r: r["id"])


def fetch(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Download BSS boreholes for the Largentière district")
    ap.add_argument("--out", type=Path, default=SNAPSHOT)
    args = ap.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    collection = json.loads(download_geojson(wfs_url()))
    collection["retrieved"] = date.today().isoformat()  # GeoJSON allows extra top-level members
    args.out.write_text(json.dumps(collection, ensure_ascii=False, separators=(",", ":")))
    print(f"{len(collection['features'])} boreholes -> {args.out}")


def download_geojson(url: str, attempts: int = 4, wait_s: float = 15.0) -> bytes:
    """GET a GeoJSON document, retrying when BRGM's service answers with anything else."""
    problem = ""
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=180) as resp:  # noqa: S310 (fixed https URL)
                data, status, ctype = resp.read(), resp.status, resp.headers.get("content-type", "")
            if data.lstrip().startswith(b"{"):
                return data
            problem = f"HTTP {status}, {ctype or 'no content type'}, {len(data)} bytes: {data[:200]!r}"
        except OSError as exc:  # URLError, HTTPError and timeouts
            problem = repr(exc)
        print(f"attempt {attempt}/{attempts}: not GeoJSON ({problem})")
        if attempt < attempts:
            time.sleep(wait_s * attempt)
    raise SystemExit(f"BRGM WFS gave no GeoJSON after {attempts} attempts: {problem}")

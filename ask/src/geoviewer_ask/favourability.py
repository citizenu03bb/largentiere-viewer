"""The favourability layer as the app shows it: the same evidence image and metadata.

Reading the app's own files keeps the answers' numbers identical to the
"why this cell" panel.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .mapdata import DATA_DIR


@dataclass
class Cell:
    lon: float
    lat: float
    trias: bool
    contact: float
    faults: float
    score: float
    top: float  # share of the map area scored at least as high


def _mercator_y(lat: float) -> float:
    r = math.radians(lat)
    return math.log(math.tan(math.pi / 4 + r / 2))


class Favourability:
    def __init__(self, meta: dict, evidence: np.ndarray):
        self.meta = meta
        self.evidence = evidence  # height x width x 4, uint8

    @classmethod
    def load(cls, data_dir: Path = DATA_DIR) -> Favourability | None:
        """None when the pipeline's prospectivity step has not been run."""
        meta_path, png = data_dir / "favourability.json", data_dir / "evidence.png"
        if not (meta_path.exists() and png.exists()):
            return None
        with Image.open(png) as img:
            evidence = np.asarray(img.convert("RGBA"))
        return cls(json.loads(meta_path.read_text()), evidence)

    def top_share(self, score: float) -> float:
        q = self.meta["score_quantiles"]
        below = sum(1 for v in q if v < score)
        return max(0.0, 1 - below / (len(q) - 1))  # a score above the top quantile is in the top 0%

    def cell_at(self, lon: float, lat: float) -> Cell | None:
        west, south, east, north = self.meta["bounds"]
        u = (lon - west) / (east - west)
        v = (_mercator_y(north) - _mercator_y(lat)) / (_mercator_y(north) - _mercator_y(south))
        if not (0 <= u < 1 and 0 <= v < 1):
            return None
        h, w = self.evidence.shape[:2]
        r, g, b, _ = (int(x) for x in self.evidence[int(v * h), int(u * w)])
        if r == 0:
            return None
        wts = self.meta["weights"]
        trias, contact, faults = r == 255, g / 255, b / 255
        score = wts["host"] * trias + wts["contact"] * contact + wts["faults"] * faults
        return Cell(lon, lat, trias, contact, faults, score, self.top_share(score))

    def formations(self, area: str) -> list[dict]:
        return self.meta.get("formations", {}).get(area, [])

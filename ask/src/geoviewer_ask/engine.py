"""Answer a question about the map from the map's own data.

1. Plan: the chat model turns the question into filters and a legend search
   phrase, constrained by a JSON schema.
2. Evidence: Python runs the filters, searches the legend by embedding, and
   counts the formations that host the matching sites and boreholes.
3. Answer: the chat model answers from that evidence only, citing tags such
   as [F-123]; citations that are not in the evidence are removed.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .llm import LLM
from .mapdata import DISTRICT, MapData

PURPOSES = ["metals", "water", "geothermal", "geotechnical", "geology", "other"]
SITE_KINDS = ["vein", "stockwork", "stratiform", "occurrence", "placer", "old_mine", "mine_shaft"]
SUBSTANCES = ["Pb", "Zn", "Ag", "Ba", "F", "Fe", "Cu", "Au", "As", "Sb", "Q"]
RETRIEVED_FORMATIONS = 4
HOST_FORMATIONS = 5
EXAMPLES = 6
CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache"
# Depth phrases are parsed in code: the model sometimes swaps minimum and maximum.
_NUM = r"(\d[\d\s.,]*)\s*(?:m\b|mètres?|meters?|metres?)"
MIN_DEPTH = re.compile(r"(?:deeper than|more than|over|above|beyond|at least|plus de|au-delà de|au moins|>=?)\s*" + _NUM, re.I)
MAX_DEPTH = re.compile(r"(?:shallower than|less than|under|below|at most|moins de|au plus|<=?)\s*" + _NUM, re.I)
CITATION = re.compile(r"\[(F|B|S)-([A-Za-z0-9_/]+)\]")

_list = lambda values: {"type": "array", "items": {"type": "string", "enum": values}}  # noqa: E731
_depth = {"type": ["number", "null"]}
PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "about_map": {"type": "boolean"},
        "area": {"type": "string", "enum": ["district", "ardeche"]},
        "legend_query": {"type": ["string", "null"]},
        "boreholes": {
            "type": "object",
            "properties": {
                "include": {"type": "boolean"},
                "purposes": _list(PURPOSES),
                "substances": _list(SUBSTANCES),
                "min_depth": _depth,
                "max_depth": _depth,
            },
            "required": ["include", "purposes", "substances", "min_depth", "max_depth"],
        },
        "sites": {
            "type": "object",
            "properties": {"include": {"type": "boolean"}, "kinds": _list(SITE_KINDS), "substances": _list(SUBSTANCES)},
            "required": ["include", "kinds", "substances"],
        },
    },
    "required": ["about_map", "area", "legend_query", "boreholes", "sites"],
}

PLAN_SYSTEM = f"""You turn questions about a geological map of the Largentière district
(Ardèche, France) into search parameters. The map has:
- geological formations, each with a French legend text;
- boreholes with a purpose ({", ".join(PURPOSES)}), substances searched
  ({", ".join(SUBSTANCES)}) and a depth in metres;
- mineral sites with a kind ({", ".join(SITE_KINDS)}) and substances
  (Pb lead, Zn zinc, Ag silver, Ba barite, F fluorite, Au gold, Q quartz, ...).

Fill the schema:
- about_map: false if the question is not about this map's geology, boreholes or mineral sites.
- area: "ardeche" only if the question asks about the whole department; otherwise "district"
  (the area around Largentière). Boreholes are only available for the district.
- legend_query: a short French phrase describing the rocks or formations the question is
  about (for example "grès et conglomérats du Trias"), or null if rocks are not involved.
- boreholes.include / sites.include: true only if the question needs them.
- For questions about ore, mineralisation or a metal, include both the mineral sites with
  those substances and the boreholes drilled for metals.
- Leave a list empty to mean "any". Use depths only if the question gives one."""

ANSWER_SYSTEM = """You answer questions about a geological map of the Largentière district
(Ardèche, France) using only the evidence provided.
Rules:
- Use only facts stated in the evidence. Cite each fact with its tag, written exactly
  as given: [F-123] for a formation, [B-...] for a borehole, [S-12] for a mineral site.
- Counts in the evidence are computed from the map: you may use them.
- A mineral site lies on its formation at the surface. A borehole's formation is only the
  rock at its collar, where drilling started: never say it hosts the mineralisation the
  hole was looking for, which lies at depth.
- Name each formation with a few words quoted from its French legend text, followed by
  its tag, for example: "grès et conglomérats" [F-12]. The app shows the notation in the
  tag, so do not write it. Do not translate legend terms.
- If the evidence does not answer the question, say so plainly.
- Never estimate resources, grades or the chance of finding ore.
- Answer in the language of the question, in at most 120 words, plain text without markdown."""


@dataclass
class Plan:
    about_map: bool = True
    area: str = "district"
    legend_query: str | None = None
    boreholes: dict = field(default_factory=lambda: {"include": False})
    sites: dict = field(default_factory=lambda: {"include": False})

    @classmethod
    def parse(cls, raw: str, question: str) -> Plan:
        """Parse the model's plan; on malformed output fall back to a legend search."""
        try:
            d = json.loads(raw)
            plan = cls(
                about_map=bool(d.get("about_map", True)),
                area="ardeche" if d.get("area") == "ardeche" else "district",
                legend_query=(d.get("legend_query") or None),
                boreholes=_clean_filter(d.get("boreholes") or {}, {"purposes": PURPOSES, "substances": SUBSTANCES}),
                sites=_clean_filter(d.get("sites") or {}, {"kinds": SITE_KINDS, "substances": SUBSTANCES}),
            )
        except (ValueError, TypeError, AttributeError):
            plan = cls(legend_query=question)
        return plan


def _clean_filter(d: dict, allowed: dict[str, list[str]]) -> dict:
    out: dict = {"include": bool(d.get("include"))}
    for key, values in allowed.items():
        out[key] = list(dict.fromkeys(v for v in d.get(key) or [] if v in values))
    for key in ("min_depth", "max_depth"):
        if isinstance(d.get(key), (int, float)) and d[key] >= 0:
            out[key] = float(d[key])
    return out


def filter_boreholes(holes: list[dict], f: dict) -> list[dict]:
    if not f.get("include"):
        return []
    out = []
    for h in holes:
        if f.get("purposes") and h["purpose"] not in f["purposes"]:
            continue
        if f.get("substances") and not set(f["substances"]) & set(h["substances"]):
            continue
        if "min_depth" in f and h["depth"] < f["min_depth"]:
            continue
        if "max_depth" in f and h["depth"] > f["max_depth"]:
            continue
        out.append(h)
    return sorted(out, key=lambda h: -h["depth"])


def filter_sites(sites: list[dict], f: dict) -> list[dict]:
    if not f.get("include"):
        return []
    out = []
    for s in sites:
        if f.get("kinds") and s["kind"] not in f["kinds"]:
            continue
        if f.get("substances") and not set(f["substances"]) & set(s["substances"]):
            continue
        out.append(s)
    return out


class LegendIndex:
    """Embedding search over the legend texts, cached on disk by content hash."""

    def __init__(self, llm: LLM, legend: dict[int, dict], cache_dir: Path = CACHE_DIR):
        self.llm = llm
        self.codes = sorted(legend)
        texts = [f"title: {legend[c]['notation'] or 'none'} | text: {legend[c]['description']}" for c in self.codes]
        digest = hashlib.sha256(json.dumps([getattr(llm, "embed_model", "x"), texts]).encode()).hexdigest()[:16]
        cache = cache_dir / f"legend-{digest}.npy"
        if cache.exists():
            vectors = np.load(cache)
        else:
            vectors = np.array(self._embed_batched(texts), dtype=np.float32)
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(cache, vectors)
        self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def _embed_batched(self, texts: list[str], size: int = 32) -> list[list[float]]:
        return [v for i in range(0, len(texts), size) for v in self.llm.embed(texts[i : i + size])]

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        q = np.array(self.llm.embed([f"task: search result | query: {query}"])[0], dtype=np.float32)
        scores = self.vectors @ (q / np.linalg.norm(q))
        best = np.argsort(-scores)[:k]
        return [(self.codes[i], float(scores[i])) for i in best]


class AskEngine:
    def __init__(self, data: MapData, llm: LLM, index: LegendIndex | None = None):
        self.data = data
        self.llm = llm
        self.index = index or LegendIndex(llm, data.legend)
        self.holes_by_id = {h["id"]: h for h in data.boreholes}

    def ask(self, question: str) -> dict:
        t0 = time.monotonic()
        plan = apply_depth_phrases(Plan.parse(self.llm.chat(PLAN_SYSTEM, f"Question: {question}", PLAN_SCHEMA), question), question)
        t_plan = time.monotonic() - t0
        if not plan.about_map:
            return self._result(question, plan, "This question is not about the map, so I can't answer it from the map data.", {}, [], [], {"plan_s": t_plan})

        evidence, formations, holes, sites = self.gather(question, plan)
        t1 = time.monotonic()
        raw = self.llm.chat(ANSWER_SYSTEM, f"Question: {question}\n\nEvidence:\n{evidence}")
        timings = {"plan_s": t_plan, "answer_s": time.monotonic() - t1}
        answer, cited = validate_citations(raw, set(formations), {h["id"] for h in holes}, {s["index"] for s in sites})
        return self._result(question, plan, answer, cited, holes, sites, timings)

    def gather(self, question: str, plan: Plan) -> tuple[str, list[int], list[dict], list[dict]]:
        """Build the evidence text; return it with the formation codes, holes and sites it covers."""
        holes = filter_boreholes(self.data.boreholes, plan.boreholes)
        sites = filter_sites(self.data.sites, plan.sites)
        if plan.area == "district":
            sites = [s for s in sites if in_district(s)]

        hosts = Counter(r["formation"] for r in [*holes, *sites] if r.get("formation") is not None)
        host_codes = [code for code, _ in hosts.most_common(HOST_FORMATIONS)]
        retrieved: list[int] = []
        if plan.legend_query or not (holes or sites):
            query = f"{question} {plan.legend_query or ''}".strip()
            retrieved = [code for code, _ in self.index.search(query, RETRIEVED_FORMATIONS)]
        formations = list(dict.fromkeys([*host_codes, *retrieved]))

        lines = []
        if formations:
            lines.append("Formations (cite as [F-code]):")
            for code in formations:
                e = self.data.legend[code]
                hole_n = sum(1 for h in holes if h.get("formation") == code)
                site_n = sum(1 for s in sites if s.get("formation") == code)
                extra = []
                if code in self.data.district_area_km2:
                    extra.append(f"{self.data.district_area_km2[code]} km² in the district")
                else:
                    extra.append("not mapped in the district")
                if site_n:
                    extra.append(f"{site_n} of the matched mineral sites lie on it")
                if hole_n:
                    extra.append(f"{hole_n} of the matched boreholes start (collar) on it")
                lines.append(f"[F-{code}] {e['notation'] or ''}: {e['description'][:400]} ({'; '.join(extra)})")
        if plan.boreholes.get("include"):
            lines.append("")
            lines.append(f"Boreholes matching {_describe(plan.boreholes)}: {len(holes)} of {len(self.data.boreholes)} in the district.")
            if holes:
                lines.append(f"Depth reached: {min(h['depth'] for h in holes):.0f} to {max(h['depth'] for h in holes):.0f} m. Deepest (cite as [B-id]):")
                for h in holes[:EXAMPLES]:
                    lines.append(
                        f"[B-{h['id']}] {h['reference']}, {h['nature'].lower()}, {h['depth']:.0f} m, purpose {h['purpose']}"
                        f"{', ' + '/'.join(h['substances']) if h['substances'] else ''}, {h['commune'] or h['place']}"
                        f"{', ' + h['date'][:4] if h['date'] else ''}, collar on {_on(h)}"
                    )
        if plan.sites.get("include"):
            lines.append("")
            lines.append(f"Mineral sites matching {_describe(plan.sites)}: {len(sites)} {'in the district' if plan.area == 'district' else 'in Ardèche'}. Examples (cite as [S-index]):")
            for s in sites[:EXAMPLES]:
                lines.append(f"[S-{s['index']}] {s['kind']}, {','.join(s['substances']) or 'no substance given'}: {s['description']}, on {_on(s)}")
        if hosts:
            lines.append("")
            site_hosts = Counter(s["formation"] for s in sites if s.get("formation") is not None)
            hole_hosts = Counter(h["formation"] for h in holes if h.get("formation") is not None)
            if site_hosts:
                lines.append("Formations the matched mineral sites lie on, most frequent first: " + ", ".join(f"[F-{c}] {n}" for c, n in site_hosts.most_common(HOST_FORMATIONS)))
            if hole_hosts:
                lines.append("Formations at the collars of the matched boreholes (surface rock, not the rock at depth): " + ", ".join(f"[F-{c}] {n}" for c, n in hole_hosts.most_common(HOST_FORMATIONS)))
        return "\n".join(lines), formations, holes, sites

    def _result(self, question, plan, answer, cited, holes, sites, timings) -> dict:
        cited_f = cited.get("F", [])
        points = [(h["lon"], h["lat"]) for h in holes] + [(s["lon"], s["lat"]) for s in sites]
        if points:
            xs, ys = zip(*points)
            bbox = [min(xs), min(ys), max(xs), max(ys)]
        else:
            fb = self.data.formation_bounds(cited_f)
            bbox = list(fb) if fb else None
        return {
            "question": question,
            "answer": answer,
            "formations": cited_f,
            "boreholes": [h["id"] for h in holes],
            "sites": [s["index"] for s in sites],
            "cited": cited,
            "bbox": bbox,
            "filters": {
                "boreholes": _describe(plan.boreholes) if plan.boreholes.get("include") else None,
                "sites": _describe(plan.sites) if plan.sites.get("include") else None,
                "area": plan.area,
            },
            "plan": {"area": plan.area, "legend_query": plan.legend_query, "boreholes": plan.boreholes, "sites": plan.sites},
            "model": self.llm.model,
            "timings": {k: round(v, 1) for k, v in timings.items()},
        }


def _metres(text: str) -> float:
    return float(re.sub(r"\s", "", text).replace(",", "."))


def apply_depth_phrases(plan: Plan, question: str) -> Plan:
    """Set depth limits from explicit phrases in the question, overriding the model."""
    lo, hi = MIN_DEPTH.search(question), MAX_DEPTH.search(question)
    if not (lo or hi):
        return plan
    f = {k: v for k, v in plan.boreholes.items() if k not in ("min_depth", "max_depth")}
    f["include"] = True
    f.setdefault("purposes", [])
    f.setdefault("substances", [])
    if lo:
        f["min_depth"] = _metres(lo.group(1))
    if hi:
        f["max_depth"] = _metres(hi.group(1))
    plan.boreholes = f
    return plan


def _on(r: dict) -> str:
    return f"[F-{r['formation']}]" if r.get("formation") is not None else "no mapped formation"


def in_district(r: dict) -> bool:
    return DISTRICT[0] <= r["lon"] <= DISTRICT[2] and DISTRICT[1] <= r["lat"] <= DISTRICT[3]


def _describe(f: dict) -> str:
    parts = [f"{k} {'/'.join(v) if isinstance(v, list) else v}" for k, v in f.items() if k != "include" and v not in ([], None)]
    return ", ".join(parts) if parts else "no filter (all)"


def validate_citations(text: str, formations: set[int], holes: set[str], sites: set[int]) -> tuple[str, dict]:
    """Keep only citations that point at evidence; drop the others from the text."""
    cited: dict[str, list] = {"F": [], "B": [], "S": []}

    def check(m: re.Match) -> str:
        kind, ref = m.group(1), m.group(2)
        valid = (
            (kind == "F" and ref.isdigit() and int(ref) in formations)
            or (kind == "B" and ref in holes)
            or (kind == "S" and ref.isdigit() and int(ref) in sites)
        )
        if not valid:
            return ""
        value = int(ref) if kind in "FS" else ref
        if value not in cited[kind]:
            cited[kind].append(value)
        return m.group(0)

    cleaned = CITATION.sub(check, text)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", cleaned)).strip()
    return cleaned, cited

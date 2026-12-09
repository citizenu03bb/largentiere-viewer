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
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .favourability import Cell, Favourability
from .llm import LLM, ModelError
from .mapdata import DISTRICT, MapData

PURPOSES = ["metals", "water", "geothermal", "geotechnical", "geology", "other"]
SITE_KINDS = ["vein", "stockwork", "stratiform", "occurrence", "placer", "old_mine", "mine_shaft"]
SUBSTANCES = ["Pb", "Zn", "Ag", "Ba", "F", "Fe", "Cu", "Au", "As", "Sb", "Q"]
RETRIEVED_FORMATIONS = 4
HOST_FORMATIONS = 5
EXAMPLES = 6
CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache"
# Depth phrases are parsed in code: the model sometimes swaps minimum and maximum.
# A number is 1,500 or 1,500.5 (English grouping), 1 500 or 1 500,5 (French grouping), or plain 500, 1500.5 or 1500,5.
_EN_GROUPED = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?"
_FR_GROUPED = r"\d{1,3}(?:\s\d{3})+(?:,\d+)?"
_NUM = rf"({_EN_GROUPED}|{_FR_GROUPED}|\d+(?:[.,]\d+)?)\s*(?:m\b|mètres?|meters?|metres?)"
EN_GROUPED = re.compile(_EN_GROUPED)
MIN_DEPTH = re.compile(r"(?:deeper than|more than|over|above|beyond|at least|plus de|au-delà de|au moins|>=?)\s*" + _NUM, re.I)
MAX_DEPTH = re.compile(r"(?:shallower than|less than|under|below|at most|moins de|au plus|<=?)\s*" + _NUM, re.I)
CITATION = re.compile(r"\[(F|B|S|M|C)-([A-Za-z0-9_/]+)\]")
# Tags the model writes with a note inside the brackets, as in [F-99 (grès)], or without brackets, as in F-99:
# rewritten as plain tags before checking, so that they are checked too.
ANNOTATED = re.compile(r"\[([FBSMC]-[A-Za-z0-9_/]+)\s*\([^()\[\]]*\)\]")
BARE = re.compile(r"(?<![\[\w-])([FBS]-[A-Za-z0-9_/]*\d[A-Za-z0-9_/]*|M-model|C-cell)\b(?![\]\w-])")
# The model sometimes groups tags, as in [F-1, F-2]: split them before checking.
GROUPED = re.compile(r"\[((?:[FBSMC]-[A-Za-z0-9_/]+)(?:\s*[,;]\s*[FBSMC]-[A-Za-z0-9_/]+)+)\]")
# Shown by the app under every answer that used the favourability layer, whatever the model wrote.
FAVOURABILITY_NOTES = [
    "Favourability is a ranking from three map layers weighted by hand, not a probability of finding ore.",
    "Its fault layer mostly measures large NE-SW faults younger than the ore; BRGM (1977) puts the ore control on NW-SE faults, barely shown on this map.",
]
RANKED_FORMATIONS = 4
# Questions about the favourability ranking are recognised in code too: the plan step may miss them.
FAVOURABILITY_WORDS = re.compile(
    r"favou?rab|favorab|prospectiv|\brank|\bclass[ée]|\bscore|this (cell|area|zone|spot)|cette (maille|zone)", re.I
)

# Plan rules applied in code, after the model (a small model like Gemma 4 E2B gets these wrong):
# the area follows the question's words, and kind or purpose filters are kept only when the
# question names a kind or a purpose; a list of every allowed value means "any".
WHOLE_DEPARTMENT = re.compile(r"ard[eè]che|whole department|tout le département|\bdepartment\b|\bdépartement\b", re.I)
DISTRICT_WORDS = re.compile(r"largenti[eè]re|district|around|near|autour|près|pres\b", re.I)
# When a question names both, as in "near Largentière in Ardèche", the district wins unless the
# question asks for the whole department in so many words.
WHOLE_WORDS = re.compile(r"\bwhole\b|\bentire\b|\ball of\b|\bacross\b|tout le département|toute l['’]ard[eè]che|\bensemble\b", re.I)
KIND_WORDS = re.compile(
    r"vein|filon|stockwerk|stockwork|stratiform|indice|showing|placer|alluvi|\bmines?\b|working|travaux|puits|shaft|gîte|gite",
    re.I,
)
# The substances a question names, by code, with their ores (galena, blende, ...). A substance filter keeps
# exactly these when the question names any: Gemini Nano sometimes lists every substance for "lead-zinc".
# "lead" is a whole word, so that "leading" names nothing.
_SUBSTANCE_SOURCES = {
    "Pb": r"\bleads?\b|plomb|\bpb\b|gal[eè]n",
    "Zn": r"zinc|\bzn\b|blende|sphal[eé]rit",
    "Ag": r"silver|\bargent",
    "Ba": r"bari?te|baryt",
    "F": r"fluori",
    "Fe": r"\biron\b|\bfer\b",
    "Cu": r"copper|cuivre",
    "Au": r"\bgold\b|[ld]['’]or\b",
    "As": r"ars[eé]n",
    "Sb": r"antimon|antimoine|stibine|stibnite",
    "Q": r"quartz",
}
SUBSTANCE_NAMES = {code: re.compile(source, re.I) for code, source in _SUBSTANCE_SOURCES.items()}
_ANY_SUBSTANCE = "|".join(_SUBSTANCE_SOURCES.values())
# A substance filter is kept only when the question names a substance, or ore and metals in general.
SUBSTANCE_WORDS = re.compile(_ANY_SUBSTANCE + r"|\bores?\b|minerai|minérali|minerali|metal|métal", re.I)
PURPOSE_WORDS = re.compile(
    r"metal|métal|\bore\b|minerai|minérali|minerali|\bleads?\b|zinc|silver|plomb|\bargent\b|exploration|water|\beau|aquifer|hydro|"
    r"geotherm|géotherm|geotech|géotech|geolog|géolog|survey|scientif|research|recherche",
    re.I,
)
# Words that make a question about this map whatever the plan says (both models refused
# "Are there any gold occurrences in Ardèche?" as off-topic, and E2B refused "Où se trouve la blende ?").
MAP_WORDS = re.compile(
    r"borehole|sondage|forage|\bwells?\b|\bpuits\b|rock|roche|formation|fault|faille|mineral|minéral|gisement|\bmines?\b|"
    + _ANY_SUBSTANCE
    + r"|trias|jurass|granite|gneiss|geolog|géolog|"
    # rock names, so that "where can one find flint?" is never refused as off-topic
    r"silex|flint|chert|calcaire|limestone|\bgr[eè]s\b|sandstone|marne|\bmarls?\b|argile|\bclays?\b|"
    r"basalt|schist|dolomi|conglom|houill|\bcoal\b|charbon|gyps|alluvi|volcan|fossil|s[eé]diment|crétac|cretac",
    re.I,
)
# An unfiltered list of every borehole or site is kept only when the question names them
# (E2B includes them all for "Why does the selected cell rank where it does?").
BOREHOLE_WORDS = re.compile(r"borehole|sondage|forage|\bwells?\b|\bpuits\b|drill|for[ée]|\bdeep|profond|depth", re.I)
SITE_WORDS = re.compile(
    r"\bsites?\b|\bmines?\b|occurrence|indice|showing|gîte|gite|deposit|gisement|vein|filon|stockw|placer|minerali|minérali|"
    r"\bores?\b|minerai|working|travaux|shaft",
    re.I,
)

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
        "favourability": {"type": "boolean"},
    },
    "required": ["about_map", "area", "legend_query", "boreholes", "sites", "favourability"],
}

PLAN_SYSTEM = f"""You turn questions about a geological map of the Largentière district
(Ardèche, France) into search parameters. The map has:
- geological formations, each with a French legend text;
- boreholes with a purpose ({", ".join(PURPOSES)}), substances searched
  ({", ".join(SUBSTANCES)}) and a depth in metres;
- mineral sites with a kind ({", ".join(SITE_KINDS)}) and substances
  (Pb lead, Zn zinc, Ag silver, Ba barite, F fluorite, Au gold, Q quartz, ...);
- an experimental favourability layer ranking map cells for Largentière-type lead-zinc.

Fill the schema:
- about_map: false if the question is not about this map's geology, boreholes or mineral sites.
- area: "ardeche" only if the question asks about the whole department; otherwise "district"
  (the area around Largentière). Boreholes are only available for the district.
- legend_query: a short French phrase describing the rocks or formations the question is
  about (for example "grès et conglomérats du Trias"), or null if rocks are not involved.
- boreholes.include / sites.include: true only if the question needs them.
- For questions about ore, mineralisation or a metal, include both the mineral sites with
  those substances and the boreholes drilled for metals.
- favourability: true if the question asks where lead-zinc is most favourable, why an area,
  a cell or a formation ranks high or low, or about the favourability or prospectivity map.
- Leave a list empty to mean "any". Use depths only if the question gives one."""

# Runtimes without constrained decoding (the browser) paste the schema into the plan prompt.
SCHEMA_IN_PROMPT = "\n\nReply with a single JSON object, nothing else, matching this JSON schema:\n" + json.dumps(PLAN_SCHEMA)

ANSWER_SYSTEM = """You answer questions about a geological map of the Largentière district
(Ardèche, France) using only the evidence provided.
Rules:
- Use only facts stated in the evidence. Cite each fact with its tag, written exactly
  as given: [F-123] for a formation, [B-...] for a borehole, [S-12] for a mineral site,
  [M-model] for the favourability model, [C-cell] for the cell selected on the map.
- Counts in the evidence are computed from the map: you may use them.
- A mineral site lies on its formation at the surface. A borehole's formation is only the
  rock at its collar, where drilling started: never say it hosts the mineralisation the
  hole was looking for, which lies at depth.
- Name each formation with a few words quoted from its French legend text, followed by
  its tag, for example: "grès et conglomérats" [F-12]. The app shows the notation in the
  tag, so do not write it. Do not translate legend terms.
- If the evidence does not answer the question, say so plainly.
- Never estimate resources, grades or the chance of finding ore.
- Favourability is a ranking from three map layers with fixed weights, not a probability.
  Explain a rank through those layers and their numbers. If faults add to it, say that the
  fault layer mostly reflects large NE-SW faults younger than the ore [M-model].
- Answer in the language of the question, in at most 120 words, plain text without markdown."""


@dataclass
class Plan:
    about_map: bool = True
    area: str = "district"
    legend_query: str | None = None
    boreholes: dict = field(default_factory=lambda: {"include": False})
    sites: dict = field(default_factory=lambda: {"include": False})
    favourability: bool = False

    @classmethod
    def parse(cls, raw: str, question: str) -> Plan:
        """Parse the model's plan; on malformed output fall back to a legend search."""
        d = first_json_object(raw)
        if d is None:
            return cls(legend_query=question)
        query = d.get("legend_query")
        return cls(
            about_map=bool(d.get("about_map", True)),
            area="ardeche" if d.get("area") == "ardeche" else "district",
            legend_query=query if isinstance(query, str) and query else None,
            boreholes=_clean_filter(d.get("boreholes"), {"purposes": PURPOSES, "substances": SUBSTANCES}),
            sites=_clean_filter(d.get("sites"), {"kinds": SITE_KINDS, "substances": SUBSTANCES}),
            favourability=bool(d.get("favourability")),
        )


def first_json_object(raw: str) -> dict | None:
    """The first JSON object in a reply, which may wrap it in ``` fences or sentences with braces of their own."""
    starts = [i for i, ch in enumerate(raw) if ch == "{"]
    for start in starts:
        depth, in_string, escaped = 0, False, False
        for i in range(start, len(raw)):
            ch = raw[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            elif ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        # NaN and Infinity are not JSON: refuse them as the browser's JSON.parse does.
                        d = json.loads(raw[start : i + 1], parse_constant=_refuse_constant)
                    except ValueError:
                        break
                    if isinstance(d, dict):
                        return d
                    break
    return None


def _refuse_constant(name: str):
    raise ValueError(f"not JSON: {name}")


def _clean_filter(d: object, allowed: dict[str, list[str]]) -> dict:
    """A filter from the plan, keeping only known values; anything malformed counts as not given."""
    if not isinstance(d, dict):
        d = {}
    out: dict = {"include": bool(d.get("include"))}
    for key, values in allowed.items():
        given = d.get(key)
        kept = list(dict.fromkeys(v for v in given if v in values)) if isinstance(given, list) else []
        out[key] = [] if len(kept) == len(values) else kept  # every value listed means "any"
    for key in ("min_depth", "max_depth"):
        v = d.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0:
            out[key] = float(v)
    return out


def depth_matches(depth: float, f: dict) -> bool:
    """A minimum above the maximum, as in "deeper than 1,500 m or shallower than 50 m", keeps the depths
    outside that band: read as "and" it could never match anything."""
    lo, hi = f.get("min_depth"), f.get("max_depth")
    if lo is not None and hi is not None and lo > hi:
        return depth >= lo or depth <= hi
    return (lo is None or depth >= lo) and (hi is None or depth <= hi)


def filter_boreholes(holes: list[dict], f: dict) -> list[dict]:
    if not f.get("include"):
        return []
    out = []
    for h in holes:
        if f.get("purposes") and h["purpose"] not in f["purposes"]:
            continue
        if f.get("substances") and not set(f["substances"]) & set(h["substances"]):
            continue
        if not depth_matches(h["depth"], f):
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
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)

    def _embed_batched(self, texts: list[str], size: int = 32) -> list[list[float]]:
        return [v for i in range(0, len(texts), size) for v in self.llm.embed(texts[i : i + size])]

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """The k legend codes closest to `query`; none when the query's embedding is all zeros."""
        got = self.llm.embed([f"task: search result | query: {query}"])
        if not got or len(got[0]) != self.vectors.shape[1]:
            raise ModelError(f"the embedding model returned {len(got)} vectors of the wrong size for one query")
        q = np.array(got[0], dtype=np.float32)
        norm = float(np.linalg.norm(q))
        if not math.isfinite(norm) or norm == 0:
            return []
        scores = self.vectors @ (q / norm)
        best = np.argsort(-scores)[:k]
        return [(self.codes[i], float(scores[i])) for i in best]


class AskEngine:
    def __init__(self, data: MapData, llm: LLM, index: LegendIndex | None = None, fav: Favourability | None = None):
        self.data = data
        self.llm = llm
        self.index = index or LegendIndex(llm, data.legend)
        self.fav = fav
        self.holes_by_id = {h["id"]: h for h in data.boreholes}

    def ask(self, question: str, cell: tuple[float, float] | None = None) -> dict:
        """Answer `question`; `cell` is the (lon, lat) of the cell selected on the favourability layer, if any."""
        t0 = time.monotonic()
        raw_plan = self.llm.chat(PLAN_SYSTEM, f"Question: {question}", PLAN_SCHEMA)
        plan = apply_question_rules(apply_depth_phrases(Plan.parse(raw_plan, question), question), question)
        if FAVOURABILITY_WORDS.search(question):
            plan.favourability = plan.about_map = True
        t_plan = time.monotonic() - t0
        if not plan.about_map:
            plan.favourability = False  # a refusal carries no favourability notes
            return self._result(question, plan, "This question is not about the map, so I can't answer it from the map data.", {}, [], [], {"plan_s": t_plan})

        picked = self.fav.cell_at(*cell) if (self.fav and cell and plan.favourability) else None
        evidence, formations, holes, sites = self.gather(question, plan, picked)
        t1 = time.monotonic()
        raw = self.llm.chat(ANSWER_SYSTEM, f"Question: {question}\n\nEvidence:\n{evidence}")
        timings = {"plan_s": t_plan, "answer_s": time.monotonic() - t1}
        extra = set()
        if self.fav and plan.favourability:
            extra.add("M-model")
        if picked:
            extra.add("C-cell")
        answer, cited = validate_citations(raw, set(formations), {h["id"] for h in holes}, {s["index"] for s in sites}, extra)
        return self._result(question, plan, answer, cited, holes, sites, timings, picked)

    def favourability_lines(self, plan: Plan, cell: Cell | None) -> tuple[list[str], list[int]]:
        """Evidence about the favourability model, the best-ranked formations and the selected cell."""
        fav = self.fav
        assert fav is not None
        m = fav.meta
        w, test = m["weights"], m["test"]
        lines = [
            "Favourability model (cite as [M-model]):",
            f"[M-model] An expert-weighted ranking of 100 m map cells for Largentière-type lead-zinc: "
            f"{w['host']} x on a Triassic formation + {w['contact']} x nearness to the basement-cover contact "
            f"(zero beyond {m['contact_reach_m'] / 1000:g} km) + {w['faults']} x nearness to a mapped fault (zero beyond "
            f"{m['fault_reach_m'] / 1000:g} km), so scores run from 0 to 1. The weights were set by hand before testing. "
            f"Test: among Triassic cells, the {test['sites_in_trias_cells']} known deposits rank above a random cell "
            f"(AUC {test['within_trias_auc']}, 90% interval {test['within_trias_auc_ci90'][0]}-{test['within_trias_auc_ci90'][1]}); "
            "being on the Trias does most of the work. Caveat: BRGM (1977) puts the ore control on NW-SE faults, "
            "barely shown on the 1:50 000 map, so the fault layer mostly measures large NE-SW faults younger than the ore. "
            "BRGM also places the Largentière ore in the Middle-Upper Muschelkalk. It is a ranking, not a probability of ore.",
        ]
        codes: list[int] = []
        ranked = [r for r in fav.formations(plan.area) if r["legend_code"] in self.data.legend][:RANKED_FORMATIONS]
        if ranked:
            where = "the district" if plan.area == "district" else "Ardèche"
            lines.append(f"Formations ranking highest in {where} (share of their area in the top 3% of the map; cite as [F-code]):")
            for r in ranked:
                e = self.data.legend[r["legend_code"]]
                codes.append(r["legend_code"])
                lines.append(
                    f"[F-{r['legend_code']}] {e['notation'] or ''}: {e['description'][:200]} "
                    f"({r['km2']} km²; mean score {r['mean_score']:.2f}; {r['share_top3']:.0%} in the top 3%, {r['share_top1']:.0%} in the top 1%)"
                )
        ranked_codes = list(codes)
        if cell:
            formation = self.data.formation_at(cell.lon, cell.lat)
            if formation is not None:
                codes.append(formation)
            km = lambda reach, v: distance_phrase(reach, v)  # noqa: E731
            top = cell.top * 100
            lines.append("Selected cell (cite as [C-cell]):")
            lines.append(
                f"[C-cell] The cell selected on the map: score {cell.score:.2f} of 1, "
                f"{'in the top 0.1%' if top < 0.1 else f'in the top {top:.1f}%'} of the map. "
                f"Host: {'on a Triassic formation' if cell.trias else 'not on the Trias'} ({w['host'] * cell.trias:.2f} of {w['host']}). "
                f"Basement-cover contact {km(m['contact_reach_m'], cell.contact)} away ({w['contact'] * cell.contact:.2f} of {w['contact']}). "
                f"Nearest mapped fault {km(m['fault_reach_m'], cell.faults)} away ({w['faults'] * cell.faults:.2f} of {w['faults']}). "
                f"Formation at the cell: {f'[F-{formation}]' if formation is not None else 'none mapped'}."
            )
            # A formation outside the ranked list still needs its legend text, or the model cannot name it.
            if formation is not None and formation not in ranked_codes and formation in self.data.legend:
                e = self.data.legend[formation]
                lines.append(f"[F-{formation}] {e['notation'] or ''}: {e['description'][:200]}")
        return lines, codes

    def gather(self, question: str, plan: Plan, cell: Cell | None = None) -> tuple[str, list[int], list[dict], list[dict]]:
        """Build the evidence text; return it with the formation codes, holes and sites it covers."""
        holes = filter_boreholes(self.data.boreholes, plan.boreholes)
        sites = filter_sites(self.data.sites, plan.sites)
        if plan.area == "district":
            sites = [s for s in sites if in_district(s)]

        hosts = Counter(r["formation"] for r in [*holes, *sites] if r.get("formation") is not None)
        host_codes = [code for code, _ in hosts.most_common(HOST_FORMATIONS)]
        with_fav = bool(plan.favourability and self.fav)
        retrieved: list[int] = []
        # the ranked formations replace the legend search when the question is only about favourability
        if plan.legend_query or not (holes or sites or with_fav):
            query = f"{question} {plan.legend_query or ''}".strip()
            retrieved = [code for code, _ in self.index.search(query, RETRIEVED_FORMATIONS)]
        fav_lines: list[str] = []
        fav_codes: list[int] = []
        if with_fav:
            fav_lines, fav_codes = self.favourability_lines(plan, cell)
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
                    km2 = self.data.district_area_km2[code]
                    extra.append(f"{km2} km² in the district" if km2 >= 0.01 else "< 0.01 km² in the district")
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
        if fav_lines:
            if lines:
                lines.append("")
            lines.extend(fav_lines)
        formations = list(dict.fromkeys([*formations, *fav_codes]))
        return "\n".join(lines), formations, holes, sites

    def _result(self, question, plan, answer, cited, holes, sites, timings, cell: Cell | None = None) -> dict:
        cited_f = cited.get("F", [])
        points = [(h["lon"], h["lat"]) for h in holes] + [(s["lon"], s["lat"]) for s in sites]
        if cell:
            points.append((cell.lon, cell.lat))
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
                "favourability": plan.favourability and self.fav is not None,
                "cell": cell is not None,
            },
            "plan": {"area": plan.area, "legend_query": plan.legend_query, "boreholes": plan.boreholes, "sites": plan.sites, "favourability": plan.favourability},
            "notes": FAVOURABILITY_NOTES if (plan.favourability and self.fav is not None) else [],
            "model": self.llm.model,
            "timings": {k: round(v, 1) for k, v in timings.items()},
        }


def _metres(text: str) -> float:
    """A number matched by _NUM, in metres: commas group thousands in 1,500 and mark decimals in 1500,5."""
    if EN_GROUPED.fullmatch(text):
        return float(text.replace(",", ""))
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


def apply_question_rules(plan: Plan, question: str) -> Plan:
    """Fix plan fields that the question's own words settle (see WHOLE_DEPARTMENT and the rest)."""
    if MAP_WORDS.search(question) or plan.sites.get("include") or plan.boreholes.get("include"):
        plan.about_map = True
    department, district = WHOLE_DEPARTMENT.search(question), DISTRICT_WORDS.search(question)
    if department and (not district or WHOLE_WORDS.search(question)):
        plan.area = "ardeche"
    elif district:
        plan.area = "district"
    if not KIND_WORDS.search(question) and plan.sites.get("kinds"):
        plan.sites = {**plan.sites, "kinds": []}
    if not SUBSTANCE_WORDS.search(question):
        for f in ("boreholes", "sites"):
            if getattr(plan, f).get("substances"):
                setattr(plan, f, {**getattr(plan, f), "substances": []})
    named = [code for code, words in SUBSTANCE_NAMES.items() if words.search(question)]
    if named:
        for f in ("boreholes", "sites"):
            if getattr(plan, f).get("substances"):
                setattr(plan, f, {**getattr(plan, f), "substances": named})
    if not PURPOSE_WORDS.search(question) and plan.boreholes.get("purposes"):
        plan.boreholes = {**plan.boreholes, "purposes": []}
    if _unfiltered(plan.boreholes) and not BOREHOLE_WORDS.search(question):
        plan.boreholes = {**plan.boreholes, "include": False}
    if _unfiltered(plan.sites) and not SITE_WORDS.search(question):
        plan.sites = {**plan.sites, "include": False}
    return plan


def _unfiltered(f: dict) -> bool:
    """Included with no filter at all: every record."""
    return bool(f.get("include")) and not any(v not in ([], None) for k, v in f.items() if k != "include")


def distance_phrase(reach_m: float, membership: float) -> str:
    """Distance recovered from a linear-decay membership, as the app's panel words it."""
    if membership <= 0:
        return f"more than {reach_m / 1000:g} km"
    km = (1 - membership) * reach_m / 1000
    return "less than 0.1 km" if km < 0.1 else f"about {km:.1f} km"


def _on(r: dict) -> str:
    return f"[F-{r['formation']}]" if r.get("formation") is not None else "no mapped formation"


def in_district(r: dict) -> bool:
    return DISTRICT[0] <= r["lon"] <= DISTRICT[2] and DISTRICT[1] <= r["lat"] <= DISTRICT[3]


def _describe(f: dict) -> str:
    parts = [f"{k} {'/'.join(v) if isinstance(v, list) else v}" for k, v in f.items() if k != "include" and v not in ([], None)]
    return ", ".join(parts) if parts else "no filter (all)"


def validate_citations(
    text: str, formations: set[int], holes: set[str], sites: set[int], extra: set[str] = frozenset()
) -> tuple[str, dict]:
    """Keep only citations that point at evidence; drop the others from the text.

    `extra` holds whole tags that are in the evidence, such as "M-model" and "C-cell".
    """
    cited: dict[str, list] = {"F": [], "B": [], "S": [], "M": [], "C": []}

    def check(m: re.Match) -> str:
        kind, ref = m.group(1), m.group(2)
        valid = (
            (kind == "F" and ref.isdigit() and int(ref) in formations)
            or (kind == "B" and ref in holes)
            or (kind == "S" and ref.isdigit() and int(ref) in sites)
            or (kind in "MC" and f"{kind}-{ref}" in extra)
        )
        if not valid:
            return ""
        value = int(ref) if kind in "FS" else ref
        if value not in cited[kind]:
            cited[kind].append(value)
        return m.group(0)

    text = GROUPED.sub(lambda m: " ".join(f"[{t.strip()}]" for t in re.split(r"[,;]", m.group(1))), text)
    text = ANNOTATED.sub(r"[\1]", text)
    text = BARE.sub(r"[\1]", text)
    cleaned = CITATION.sub(check, text)
    return tidy_after_removal(cleaned), cited


def tidy_after_removal(text: str) -> str:
    """Remove what dropping tags leaves behind: double spaces, space before punctuation, "()", ",." and the like."""
    text = re.sub(r"\[[FBSMC]-\]", "", text)  # an empty tag, as in [B-]
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\([ \t]*\)", "", text)
    text = re.sub(r"[ \t]+([.,;:)])", r"\1", text)
    text = re.sub(r"[,;:]+([.!?])", r"\1", text)
    text = re.sub(r"([,;:])[,;:]+", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()

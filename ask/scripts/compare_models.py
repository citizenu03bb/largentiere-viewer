"""Run Ask-the-map questions through several Ollama models and record plans, answers and timings.

Usage, from ask/:  uv run python scripts/compare_models.py ../.cache/compare.json

Configs: Gemma 4 E4B with the JSON schema (the local setup), E2B with the schema, and E2B
without it (schema pasted in the prompt instead), as a browser runtime without constrained
decoding would run it.
"""

import json
import re
import sys
import time
from pathlib import Path

from geoviewer_ask.engine import AskEngine
from geoviewer_ask.favourability import Favourability
from geoviewer_ask.llm import OllamaLLM
from geoviewer_ask.mapdata import MapData

QUESTIONS = [
    "Which rocks host the lead-zinc mineralisation around Largentière?",
    "Which boreholes are deeper than 500 m, and why were they drilled?",
    "Où trouve-t-on de la barytine en Ardèche ?",
    "Which formations rank highest for lead-zinc favourability, and why?",
    "Which boreholes were drilled for water near Largentière, and how deep are they?",
    "Quels sites de fluorine trouve-t-on dans le district ?",
    "What is the capital of France?",
    # Held out: written after the plan rules, not used to design them.
    "Are there any gold occurrences in Ardèche?",
    "Which boreholes shallower than 100 m were drilled for geothermal energy?",
    "Montre-moi les filons de plomb autour de Largentière.",
]
CONFIGS = [("gemma4:e4b-it-q4_K_M", True), ("gemma4:e2b-it-q4_K_M", True), ("gemma4:e2b-it-q4_K_M", False)]
TAG = re.compile(r"\[[A-Z]-[^\]]+\]")


class Recording:
    """Wraps OllamaLLM, keeps raw outputs, and can replace the schema by prompt text."""

    def __init__(self, inner: OllamaLLM, use_schema: bool):
        self.inner, self.use_schema = inner, use_schema
        self.model, self.embed_model = inner.model, inner.embed_model
        self.raw: list[str] = []

    def chat(self, system, user, schema=None):
        if schema and not self.use_schema:
            system += "\n\nReply with a single JSON object, nothing else, matching this JSON schema:\n" + json.dumps(schema)  # = SCHEMA_IN_PROMPT
            schema = None
        out = self.inner.chat(system, user, schema)
        self.raw.append(out)
        return out

    def embed(self, texts):
        return self.inner.embed(texts)


def main(out_path: str) -> None:
    data, fav = MapData.load(), Favourability.load()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for model, use_schema in CONFIGS:
        llm = Recording(OllamaLLM(model=model), use_schema)
        engine = AskEngine(data, llm, fav=fav)
        llm.inner.chat("Reply OK.", "OK?")  # load the model before timing
        for q in QUESTIONS:
            llm.raw.clear()
            t0 = time.monotonic()
            r = engine.ask(q)
            results.append({
                "model": model, "schema": use_schema, "question": q,
                "plan_raw": llm.raw[0], "plan": r["plan"], "answer": r["answer"],
                "boreholes": len(r["boreholes"]), "sites": len(r["sites"]),
                "tags_written": len(TAG.findall(llm.raw[-1])) if len(llm.raw) > 1 else 0,
                "tags_kept": len(TAG.findall(r["answer"])),
                "timings": r["timings"], "total_s": round(time.monotonic() - t0, 1),
            })
            print(f"{model} schema={use_schema} {r['timings']} {q[:50]}", flush=True)
            out.write_text(json.dumps(results, ensure_ascii=False, indent=1))  # saved as it goes


if __name__ == "__main__":
    main(sys.argv[1])

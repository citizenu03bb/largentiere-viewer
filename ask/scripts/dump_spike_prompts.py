"""Export the plan and answer prompts, with each test question's evidence, for the browser spike.

Usage, from ask/ after compare_models.py:  uv run python scripts/dump_spike_prompts.py .cache/compare.json ../web/src/spike/prompts.json

The evidence comes from Ollama E2B's plan (no schema) after the code rules, so the browser's
answer step sees exactly what the Ollama run saw.
"""

import json
import sys
from pathlib import Path

from geoviewer_ask.engine import (
    ANSWER_SYSTEM, FAVOURABILITY_WORDS, PLAN_SCHEMA, PLAN_SYSTEM, AskEngine, Plan, apply_depth_phrases, apply_question_rules,
)
from geoviewer_ask.favourability import Favourability
from geoviewer_ask.llm import OllamaLLM
from geoviewer_ask.mapdata import MapData

SCHEMA_IN_PROMPT = "\n\nReply with a single JSON object, nothing else, matching this JSON schema:\n" + json.dumps(PLAN_SCHEMA)


def main(compare_path: str, out_path: str) -> None:
    runs = [r for r in json.loads(Path(compare_path).read_text()) if r["model"].startswith("gemma4:e2b") and not r["schema"]]
    engine = AskEngine(MapData.load(), OllamaLLM(model="gemma4:e2b-it-q4_K_M"), fav=Favourability.load())
    items = []
    for r in runs:
        q = r["question"]
        plan = apply_question_rules(apply_depth_phrases(Plan.parse(r["plan_raw"], q), q), q)
        if FAVOURABILITY_WORDS.search(q):
            plan.favourability = plan.about_map = True
        evidence = engine.gather(q, plan)[0] if plan.about_map else None
        items.append({"question": q, "ollama_plan_raw": r["plan_raw"], "ollama_answer": r["answer"], "evidence": evidence})
    out = {"plan_system": PLAN_SYSTEM + SCHEMA_IN_PROMPT, "answer_system": ANSWER_SYSTEM, "items": items}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"{len(items)} questions -> {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:3])

"""HTTP API for the web app: GET /api/health, POST /api/ask. Local use only."""

from __future__ import annotations

import argparse
import logging

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .engine import AskEngine
from .llm import OllamaLLM
from .mapdata import MapData

log = logging.getLogger("geoviewer_ask")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def create_app(engine: AskEngine) -> FastAPI:
    app = FastAPI(title="Largentière map questions")

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True, "model": engine.llm.model}

    @app.post("/api/ask")
    def ask(q: Question) -> dict:
        try:
            return engine.ask(q.question.strip())
        except httpx.HTTPError as exc:
            log.exception("model call failed")
            raise HTTPException(503, f"The local model did not answer: {exc}") from exc

    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="Serve map questions on localhost")
    ap.add_argument("--port", type=int, default=8791)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    llm = OllamaLLM()
    if not llm.available():
        raise SystemExit(f"Ollama at {llm.url} needs the models {llm.model} and {llm.embed_model} (ollama pull ...)")
    print("Loading map data and the legend index…")
    engine = AskEngine(MapData.load(), llm)
    uvicorn.run(create_app(engine), host="127.0.0.1", port=args.port)

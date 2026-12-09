"""HTTP API for the web app: GET /api/health, POST /api/ask. Local use only."""

from __future__ import annotations

import argparse
import logging

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .engine import AskEngine
from .favourability import Favourability
from .llm import ModelError, OllamaLLM
from .mapdata import MapData

log = logging.getLogger("geoviewer_ask")


class Point(BaseModel):
    lon: float = Field(ge=-180, le=180)
    lat: float = Field(ge=-85.05, le=85.05)  # the Web Mercator map's limits: the poles have no y


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    cell: Point | None = None  # the cell selected on the favourability layer


def create_app(engine: AskEngine) -> FastAPI:
    app = FastAPI(title="Largentière map questions")

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True, "model": engine.llm.model, "favourability": engine.fav is not None}

    @app.post("/api/ask")
    def ask(q: Question) -> dict:
        try:
            return engine.ask(q.question.strip(), (q.cell.lon, q.cell.lat) if q.cell else None)
        except httpx.HTTPError as exc:
            log.exception("model call failed")
            raise HTTPException(503, f"The local model did not answer: {exc}") from exc
        except ModelError as exc:
            log.exception("model reply unusable")
            raise HTTPException(502, f"The local model's reply could not be used: {exc}") from exc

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
    engine = AskEngine(MapData.load(), llm, fav=Favourability.load())
    uvicorn.run(create_app(engine), host="127.0.0.1", port=args.port)

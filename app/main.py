"""
FastAPI backend + static website for the Zero-Trust Fraud Detection system.

Endpoints
---------
GET  /                  -> dashboard (static/index.html)
GET  /api/health        -> service + model status
GET  /api/benchmark     -> model benchmark table (reports/benchmark_results.json)
GET  /api/schema        -> form fields, dropdown choices, defaults
GET  /api/shap-global   -> global SHAP feature importance
POST /api/predict       -> score a transaction (risk band + XAI reasons)

Run:  uvicorn app.main:app --reload
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src import config

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Zero-Trust Fraud Detection API",
    description="Security Trinity — fraud scoring, benchmarking and XAI.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


class TransactionInput(BaseModel):
    """Free-form field map; unknown / missing fields fall back to defaults."""
    fields: dict = {}


def _read_json(path: Path):
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_trained": config.BEST_MODEL_PATH.exists(),
        "benchmark_ready": config.BENCHMARK_RESULTS.exists(),
    }


@app.get("/api/benchmark")
def benchmark():
    data = _read_json(config.BENCHMARK_RESULTS)
    if data is None:
        return JSONResponse({"error": "Run `python -m src.train` first."}, 503)
    return data


@app.get("/api/shap-global")
def shap_global():
    data = _read_json(config.SHAP_GLOBAL_PATH)
    if data is None:
        return JSONResponse({"error": "SHAP report not generated yet."}, 503)
    return data


@app.get("/api/schema")
def schema():
    meta = _read_json(config.FEATURE_META_PATH)
    if meta is None:
        return JSONResponse({"error": "Train the model first."}, 503)
    return {
        "key_fields": meta.get("key_fields", []),
        "categorical_choices": meta.get("categorical_choices", {}),
        "numeric_columns": meta.get("numeric_columns", []),
        "defaults": {k: meta["defaults"].get(k)
                     for k in meta.get("key_fields", [])},
        "best_model": meta.get("best_model"),
    }


@app.post("/api/predict")
def predict(payload: TransactionInput):
    # Imported lazily so the server can start even before training completes.
    from src.predict import score
    try:
        return score(payload.fields)
    except FileNotFoundError:
        return JSONResponse({"error": "Model not trained. Run `python -m src.train`."}, 503)


# Static assets + SPA entry point. Mount defensively — if the assets are not
# bundled (misconfigured serverless deploy) the API still starts instead of
# crashing the whole function on import.
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    idx = STATIC_DIR / "index.html"
    if idx.exists():
        return FileResponse(idx)
    return JSONResponse(
        {"error": "Static assets not found. API is up — try /api/health."}, 500
    )

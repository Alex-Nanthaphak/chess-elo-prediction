from contextlib import asynccontextmanager
import os
from pathlib import Path
import shutil
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import MODEL_PATH, STOCKFISH_PATH
from src.data_loader import fetch_chesscom_pgn, fetch_lichess_pgn
from src.predict import predict_elo_from_pgn


def _resolve_stockfish_path() -> str | None:
    candidates = [
        os.getenv("STOCKFISH_PATH"),
        STOCKFISH_PATH,
        shutil.which("stockfish"),
        "/usr/games/stockfish",
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return str(path)
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(MODEL_PATH)
    if not model_path.exists():
        raise RuntimeError(f"Modèle introuvable : {model_path}")
    pipeline = joblib.load(model_path)
    app.state.pipeline = pipeline
    model = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else pipeline
    app.state.model_name = type(model).__name__ if model is not None else None
    app.state.model_file = model_path.name
    app.state.stockfish_path = _resolve_stockfish_path()
    yield


app = FastAPI(
    title="Chess Elo Prediction API",
    description="API de prédiction du classement Elo aux échecs (PGN + Stockfish + XGBoost + LightGBM + CatBoost).",
    version="1.0.0",
    lifespan=lifespan,
)


class PgnRequest(BaseModel):
    pgn_text: str = Field(..., min_length=10, description="Une ou plusieurs parties au format PGN.")
    time_limit: float = Field(0.05, ge=0.01, le=0.5, description="Temps d'analyse Stockfish par coup (s).")


class PlayerRequest(BaseModel):
    platform: Literal["Lichess", "Chess.com"] = "Lichess"
    username: str = Field(..., min_length=2, description="Nom d'utilisateur sur la plateforme.")
    max_games: int = Field(5, ge=1, le=20, description="Nombre de parties récentes à analyser.")
    time_limit: float = Field(0.05, ge=0.01, le=0.5, description="Temps d'analyse Stockfish par coup (s).")


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, pd.DataFrame):
        clean = obj.replace([np.inf, -np.inf], np.nan)
        return clean.astype(object).where(pd.notna(clean), None).to_dict(orient="records")
    if isinstance(obj, dict):
        return {k: _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if (np.isnan(obj) or np.isinf(obj)) else float(obj)
    return obj


@app.get("/health")
def health_check():
    sf_path = getattr(app.state, "stockfish_path", None)
    return {
        "status": "ok",
        "model_loaded": getattr(app.state, "pipeline", None) is not None,
        "model_name": getattr(app.state, "model_name", None),
        "model_file": getattr(app.state, "model_file", None),
        "stockfish_available": bool(sf_path and os.path.exists(sf_path)),
    }


@app.post("/predict/pgn")
def predict_pgn_endpoint(req: PgnRequest):
    try:
        res = predict_elo_from_pgn(
            req.pgn_text,
            pipeline=app.state.pipeline,
            stockfish_path=app.state.stockfish_path,
            time_limit=req.time_limit,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur lors de l'analyse : {exc}")

    return _to_json_safe(res)


@app.post("/predict/player")
def predict_player_endpoint(req: PlayerRequest):
    try:
        pgn_text = (
            fetch_lichess_pgn(req.username, max_games=req.max_games)
            if req.platform == "Lichess"
            else fetch_chesscom_pgn(req.username, max_games=req.max_games)
        )
        res = predict_elo_from_pgn(
            pgn_text,
            pipeline=app.state.pipeline,
            stockfish_path=app.state.stockfish_path,
            time_limit=req.time_limit,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la prédiction : {exc}")

    return _to_json_safe(res)
"""
backend/main.py — FastAPI Haircut Recommendation API
POST /predict  →  ml_prediction, confidence, collaborative_suggestion, top_3_predictions
"""

from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator

# ─────────────────────────────────────────────────────────────
# PATHS — resolve relative to project root regardless of cwd
# ─────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"
DATA_PATH = ROOT / "data" / "dataset.csv"

FEATURES = ["face_shape", "hair_type", "hair_length", "age_group", "hair_volume"]
TARGET   = "hairstyle"

VALID = {
    "face_shape"  : {"Heart", "Diamond", "Oval", "Round", "Square"},
    "hair_type"   : {"Curly", "Wavy", "Straight"},
    "hair_length" : {"Short", "Medium", "Long"},
    "age_group"   : {"Teen", "Adult", "Senior"},
    "hair_volume" : {"Low", "Medium", "High"},
}

# ─────────────────────────────────────────────────────────────
# GLOBALS (populated on startup)
# ─────────────────────────────────────────────────────────────
state: dict = {}


def _load_assets():
    """Load model, encoders, dataset into module-level state dict."""
    model_path = MODEL_DIR / "haircut_model.pkl"
    enc_path   = MODEL_DIR / "label_encoders.pkl"
    name_path  = MODEL_DIR / "best_model_name.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Run `python model/train_compare.py` first."
        )

    state["model"]      = joblib.load(model_path)
    state["encoders"]   = joblib.load(enc_path)
    state["model_name"] = joblib.load(name_path) if name_path.exists() else "best_model"
    state["df"]         = pd.read_csv(DATA_PATH)
    print(f"[OK] Loaded model : {state['model_name']}")
    print(f"[OK] Dataset rows : {len(state['df'])}")


# ─────────────────────────────────────────────────────────────
# LIFESPAN
# ─────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_assets()
    yield
    state.clear()


# ─────────────────────────────────────────────────────────────
# APP
# ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="Haircut Recommendation API",
    description="ML-powered female haircut recommendation using Random Forest / LightGBM + Collaborative Filtering",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # tighten in prod: ["http://localhost:5173"]
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────
# SCHEMAS
# ─────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    face_shape  : str
    hair_type   : str
    hair_length : str
    age_group   : str
    hair_volume : str

    @field_validator("face_shape")
    @classmethod
    def validate_face_shape(cls, v):
        if v not in VALID["face_shape"]:
            raise ValueError(f"face_shape must be one of {sorted(VALID['face_shape'])}")
        return v

    @field_validator("hair_type")
    @classmethod
    def validate_hair_type(cls, v):
        if v not in VALID["hair_type"]:
            raise ValueError(f"hair_type must be one of {sorted(VALID['hair_type'])}")
        return v

    @field_validator("hair_length")
    @classmethod
    def validate_hair_length(cls, v):
        if v not in VALID["hair_length"]:
            raise ValueError(f"hair_length must be one of {sorted(VALID['hair_length'])}")
        return v

    @field_validator("age_group")
    @classmethod
    def validate_age_group(cls, v):
        if v not in VALID["age_group"]:
            raise ValueError(f"age_group must be one of {sorted(VALID['age_group'])}")
        return v

    @field_validator("hair_volume")
    @classmethod
    def validate_hair_volume(cls, v):
        if v not in VALID["hair_volume"]:
            raise ValueError(f"hair_volume must be one of {sorted(VALID['hair_volume'])}")
        return v


class PredictResponse(BaseModel):
    ml_prediction           : str
    confidence              : float
    collaborative_suggestion: str
    top_3_predictions       : List[str]
    model_used              : str


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def _encode_input(req: PredictRequest) -> np.ndarray:
    enc   = state["encoders"]
    coded = [enc[f].transform([getattr(req, f)])[0] for f in FEATURES]
    return np.array(coded, dtype=float).reshape(1, -1)


def _collaborative_recommend(req: PredictRequest, top_n: int = 5) -> str:
    enc     = state["encoders"]
    df      = state["df"]

    user_arr = np.array(
        [enc[f].transform([getattr(req, f)])[0] for f in FEATURES],
        dtype=float,
    )

    ds_enc = df[FEATURES].copy()
    for feat in FEATURES:
        ds_enc[feat] = enc[feat].transform(df[feat])

    data_mat  = ds_enc.values.astype(float)
    dists     = np.mean(data_mat != user_arr, axis=1)
    top_idx   = np.argsort(dists)[:top_n]
    neighbour = df.iloc[top_idx][TARGET].values
    return str(pd.Series(neighbour).mode()[0])


# ─────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def root():
    return {
        "status"     : "ok",
        "model"      : state.get("model_name", "not loaded"),
        "dataset_rows": len(state.get("df", [])),
    }


@app.get("/options", tags=["Meta"])
def get_options():
    """Returns valid values for every input field."""
    return {k: sorted(list(v)) for k, v in VALID.items()}


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict(req: PredictRequest):
    try:
        model = state["model"]
        enc   = state["encoders"]

        X = _encode_input(req)

        # ML prediction
        pred_enc   = model.predict(X)[0]
        pred_label = enc[TARGET].inverse_transform([pred_enc])[0]

        # Confidence + top-3
        if hasattr(model, "predict_proba"):
            proba      = model.predict_proba(X)[0]
            confidence = float(round(proba.max(), 4))
            top3_idx   = np.argsort(proba)[::-1][:3]
            top3       = list(enc[TARGET].inverse_transform(top3_idx))
        else:
            confidence = 1.0
            top3       = [pred_label]

        # Collaborative suggestion
        collab = _collaborative_recommend(req)

        return PredictResponse(
            ml_prediction            = pred_label,
            confidence               = confidence,
            collaborative_suggestion = collab,
            top_3_predictions        = top3,
            model_used               = state.get("model_name", "unknown"),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

"""
FastAPI service — load the model once at startup, validate input with Pydantic.

Run:   uvicorn src.app:app --reload
Docs:  http://localhost:8000/docs   (Swagger UI — a free test page)
"""
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.features import RAW_COLUMNS, build_pipeline, load_data
from sklearn.linear_model import LogisticRegression

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"


def _load_model():
    """Load the trained bundle, or train a quick fallback so the demo always runs."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)["model"]
    X, y = load_data()
    return build_pipeline(LogisticRegression(max_iter=1000)).fit(X, y)


model = _load_model()           # loaded ONCE at import/startup, not per request
app = FastAPI(title="Titanic Survival API", version="1.0")


class Passenger(BaseModel):
    pclass: Literal[1, 2, 3]
    sex: Literal["male", "female"]
    age: Optional[float] = Field(None, ge=0, le=120)
    sibsp: int = Field(0, ge=0)
    parch: int = Field(0, ge=0)
    fare: float = Field(..., ge=0)
    embarked: Optional[Literal["C", "Q", "S"]] = None


class Prediction(BaseModel):
    survived: bool
    probability: float


@app.get("/")
def health():
    return {"status": "ok", "model": type(model.named_steps["model"]).__name__}


@app.post("/predict", response_model=Prediction)
def predict(passenger: Passenger):
    row = pd.DataFrame([passenger.model_dump()])[RAW_COLUMNS]
    proba = float(model.predict_proba(row)[0, 1])
    return Prediction(survived=proba >= 0.5, probability=round(proba, 4))

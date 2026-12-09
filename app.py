"""Optional bonus: FastAPI service wrapping the same serialized pipeline.

Run:   uvicorn app:app --host 127.0.0.1 --port 8000
Docs:  http://127.0.0.1:8000/docs
Call:  curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @examples/digit_3.json
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StrictFloat, StrictInt

from digits_utils import MODEL_PATH, InputValidationError, predict_digit

_state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load once at start-up; if the file is missing, the service still starts and
    # /predict answers 503 with a clear message instead of crashing.
    _state["model"] = joblib.load(MODEL_PATH) if MODEL_PATH.is_file() else None
    yield
    _state.clear()


app = FastAPI(title="Handwritten digit classifier", version="1.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    # Strict types: JSON numbers only. Strings like "5" and booleans are rejected (422),
    # exactly as predict.py does; digits_utils.validate_pixels then enforces 8x8 and 0..16.
    pixels: list[list[StrictInt | StrictFloat]] = Field(..., description="8x8 matrix of pixel values in [0, 16]")


class PredictResponse(BaseModel):
    predicted_digit: int
    confidence: float
    probabilities: dict[str, float]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _state.get("model") is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> dict:
    model = _state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model file not found. Run 'python train.py' first.")
    try:
        return predict_digit(model, req.pixels)
    except InputValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

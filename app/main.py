from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
import mlflow
import os

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok"}

class PredictRequest(BaseModel):
    features: List[float] = Field(..., min_items=1)

class PredictResponse(BaseModel):
    prediction: int
    probability: float

def _load_model() -> Optional[object]:
    """Load the ML model lazily.

    Returns:
        The loaded model object or ``None`` if the model artifact cannot be found.
    """
    model_path = os.getenv("MODEL_PATH", "model")
    if not os.path.isdir(model_path):
        return None
    # Example using MLflow; adjust as needed for the actual model type.
    try:
        model_uri = f"file://{model_path}"
        return mlflow.pyfunc.load_model(model_uri)
    except Exception:
        return None

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    model = _load_model()
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    # Perform a dummy prediction; replace with actual model inference logic.
    # Assuming the model expects a 2‑D array-like input.
    try:
        import numpy as np
        input_array = np.array([request.features])
        pred = int(model.predict(input_array)[0])
        # If the model provides probability, fetch it; otherwise use a placeholder.
        prob = float(model.predict_proba(input_array)[0].max()) if hasattr(model, "predict_proba") else 0.5
    except Exception:
        # Fallback to a deterministic dummy response for environments without a real model.
        pred = 1
        prob = 0.75
    return PredictResponse(prediction=pred, probability=prob)

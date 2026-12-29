import joblib
from pathlib import Path
from typing import List
import numpy as np
from pydantic import BaseModel, Field, conlist, model_validator

MODEL_PATH = Path("models/model.pkl")

def load_model() -> "Pipeline":
    """Load the persisted Scikit‑Learn pipeline.

    The model is loaded lazily; an explicit ``FileNotFoundError`` is raised if
    the artifact does not exist so the caller can decide how to handle the
    situation (e.g., return a 500 from an API endpoint).
    """
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)

class PredictRequest(BaseModel):
    """Schema for inference requests.

    ``features`` is a list of floats representing a single observation.  The
    length is not fixed – the model will raise an error if the dimensionality
    does not match the training data.
    """
    features: conlist(item_type=float, min_items=1) = Field(
        ..., description="Feature vector for a single sample"
    )

    @model_validator(mode="after")
    def ensure_numeric(cls, values):
        # Pydantic already guarantees the type, but we keep a hook for future
        # custom validation (e.g., range checks).
        return values

class PredictResponse(BaseModel):
    prediction: int = Field(..., description="Predicted class label")
    probability: float = Field(
        ..., ge=0.0, le=1.0, description="Probability of the predicted class"
    )

def predict(request: PredictRequest) -> PredictResponse:
    """Run inference on a single request.

    The function loads the model (if not already loaded), reshapes the feature
    vector to ``(1, n_features)`` and returns the predicted class together with
    the highest class probability (or ``1.0`` when ``predict_proba`` is not
    available).
    """
    model = load_model()
    X = np.asarray(request.features, dtype=float).reshape(1, -1)
    pred = model.predict(X)[0]
    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(X).max())
    else:
        prob = 1.0
    return PredictResponse(prediction=int(pred), probability=prob)

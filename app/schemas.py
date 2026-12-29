from typing import List

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Schema for prediction input.

    The ``features`` field expects a non‑empty list of numeric values.  Using
    ``List[float]`` together with ``Field(..., min_items=1)`` provides the same
    validation semantics that ``conlist`` offered in Pydantic v1 while being
    compatible with Pydantic v2.
    """

    features: List[float] = Field(..., min_items=1)


class PredictionResponse(BaseModel):
    """Schema for prediction output.

    ``prediction`` is an integer class label and ``probability`` is a float in
    the range ``[0.0, 1.0]`` representing the confidence of the prediction.
    """

    prediction: int
    probability: float

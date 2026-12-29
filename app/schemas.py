from typing import List
from pydantic import BaseModel, Field

class PredictRequest(BaseModel):
    features: List[float] = Field(..., min_items=1)

class PredictResponse(BaseModel):
    prediction: int
    probability: float

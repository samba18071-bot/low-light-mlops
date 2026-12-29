from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from src.predict import PredictRequest, PredictResponse, load_model, predict as predict_fn

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        model = load_model()
    except FileNotFoundError:
        model = None
    app.state.model = model
    yield
    # No teardown needed

app = FastAPI(title="Low‑Light Enhancement Detector API", lifespan=lifespan)

@app.get("/health", response_model=dict)
async def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
async def predict_endpoint(request: PredictRequest):
    model = app.state.model
    if model is None:
        try:
            model = load_model()
            app.state.model = model
        except FileNotFoundError as exc:
            raise HTTPException(status_code=500, detail=str(exc))
    return predict_fn(request)

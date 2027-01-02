"""FastAPI service.   Run:  py -m uvicorn app.main:app --reload     then open http://127.0.0.1:8000/docs"""
import json
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from app.schemas import BatchRequest, BatchResponse, PredictRequest, Prediction


def load_predictor():
    """Build the real predictor from settings (environment variables, with local defaults)."""
    from app.predictor import TransformersPredictor   # heavy import kept out of module import time

    with open(os.getenv("CONFIG_PATH", "results/temperature.json")) as f:
        cfg = json.load(f)
    threshold = cfg["after"]["threshold"]
    if threshold is None:
        raise RuntimeError("No review threshold in the config; rerun calibrate.py")
    return TransformersPredictor(os.getenv("MODEL_ID", "models/final_s42"), cfg["temperature"], threshold)


def create_app(predictor=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = predictor if predictor is not None else load_predictor()
        yield

    app = FastAPI(title="Banking77 intent classifier", version="0.1.0", lifespan=lifespan,
                  description="Predicts which of 77 banking intents a customer query expresses, "
                              "with a calibrated confidence and a flag for human review.")

    def get_predictor(request: Request):
        p = getattr(request.app.state, "predictor", None)
        if p is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")
        return p

    @app.get("/health")
    def health(request: Request):
        return {"status": "ok", "model_loaded": getattr(request.app.state, "predictor", None) is not None}

    @app.post("/predict", response_model=Prediction)
    def predict(body: PredictRequest, request: Request):
        return get_predictor(request).predict([body.text])[0]

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(body: BatchRequest, request: Request):
        return {"predictions": get_predictor(request).predict(body.texts)}

    return app


app = create_app()

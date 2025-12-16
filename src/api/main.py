import os
import joblib
from fastapi import FastAPI
from src.api.pydantic_models import PredictRequest, PredictResponse

app = FastAPI(title="Credit Risk API", version="1.0")

MODEL_PATH = os.getenv("MODEL_PATH", "models/best_model.joblib")
_model = None

def load_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model

def prob_to_score(prob: float) -> int:
    score = int(round((1.0 - prob) * 1000))  # 0–1000
    return max(0, min(1000, score))

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    model = load_model()
    X = [req.model_dump()]
    prob = float(model.predict_proba(X)[:, 1][0])
    return PredictResponse(
        risk_probability=prob,
        credit_score=prob_to_score(prob),
        is_high_risk=int(prob >= 0.5),
    )

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from app.database import init_db, save_prediction, fetch_predictions, count_predictions
from app.model import load_model, predict_message

model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    init_db()
    try:
        model = load_model()
    except FileNotFoundError:
        model = None
    yield


app = FastAPI(
    title="SMS Spam Detection API",
    description="Classifies SMS messages as spam or ham using a TF-IDF + ML pipeline.",
    version="1.0.0",
    lifespan=lifespan,
)


class SMSRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=5000, examples=[
        "Congratulations! You have won a free prize. Call now."
    ])


class PredictionResponse(BaseModel):
    message: str
    prediction: str
    spam_probability: float
    saved_record_id: int


@app.get("/")
def home():
    return {
        "project": "SMS Spam Detection and Classification",
        "status": "running",
        "docs": "/docs",
        "train_model_first": model is None,
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict_sms(payload: SMSRequest):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not trained. Run `python train_model.py` and restart the API.",
        )

    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Message cannot be blank.")

    prediction, spam_probability = predict_message(model, message)
    record_id = save_prediction(message, prediction, spam_probability)

    return PredictionResponse(
        message=message,
        prediction=prediction,
        spam_probability=round(spam_probability, 6),
        saved_record_id=record_id,
    )


@app.get("/predictions")
def get_prediction_logs(limit: int = Query(default=100, ge=1, le=1000)):
    return {"total_records": count_predictions(), "records": fetch_predictions(limit)}


@app.get("/stats")
def get_stats():
    records = fetch_predictions(1000)
    spam_count = sum(1 for row in records if row["prediction"] == "spam")
    ham_count = sum(1 for row in records if row["prediction"] == "ham")
    return {
        "records_returned": len(records),
        "spam_predictions": spam_count,
        "ham_predictions": ham_count,
        "note": "Counts are based on the latest 1000 prediction records.",
    }

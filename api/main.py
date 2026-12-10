import json
import sqlite3
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI

from api.schemas import Transaction
from src.models.predict import predict_one


DB_PATH = Path("data/predictions.db")


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS predictions (transaction_id TEXT, timestamp TEXT, probability REAL, prediction TEXT, model_version TEXT)")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="SmartBank Fraud Detection API", version="1.0", lifespan=lifespan)


@app.get("/health")
def health():
    model_exists = Path("models/model.joblib").exists()
    return {"status": "ok" if model_exists else "model_not_ready", "model_loaded": model_exists}


@app.post("/predict")
def predict(transaction: Transaction):
    transaction_id = str(uuid.uuid4())
    result = predict_one(transaction.model_dump())
    response = {"transaction_id": transaction_id, **result}
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO predictions VALUES (?, ?, ?, ?, ?)",
            (transaction_id, datetime.now(timezone.utc).isoformat(), result["fraud_probability"], result["prediction"], result["model_version"]),
        )
    return response

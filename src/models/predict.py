import joblib
import pandas as pd

MODEL_PATH = "models/model.joblib"


def predict_one(features: dict, threshold: float = 0.5) -> dict:
    model = joblib.load(MODEL_PATH)
    frame = pd.DataFrame([features])
    probability = float(model.predict_proba(frame)[:, 1][0])
    prediction = "suspicious" if probability >= threshold else "normal"
    return {
        "fraud_probability": probability,
        "risk_level": "high" if probability >= 0.8 else "medium" if probability >= threshold else "low",
        "prediction": prediction,
        "model_version": "local",
    }

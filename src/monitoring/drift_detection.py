import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def detect_drift(reference_path: str, current_path: str, threshold: float = 0.05) -> dict:
    reference = pd.read_csv(reference_path)
    current = pd.read_csv(current_path)
    columns = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]
    feature_results = {}
    drifted = 0
    for column in columns:
        statistic, p_value = ks_2samp(reference[column].dropna(), current[column].dropna())
        drift = bool(p_value < threshold)
        drifted += int(drift)
        feature_results[column] = {"ks_statistic": float(statistic), "p_value": float(p_value), "drift": drift}
    report = {
        "drift_threshold": threshold,
        "drifted_features": drifted,
        "total_features": len(columns),
        "drift_detected": drifted > 0,
        "features": feature_results,
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/drift_report.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    frame = pd.read_csv("data/raw/creditcard.csv")
    reference = frame.iloc[: len(frame) // 2]
    rng = np.random.default_rng(42)
    current = frame.iloc[len(frame) // 2:].copy()
    feature_names = [f"V{i}" for i in range(1, 29)]
    current[feature_names] += rng.normal(0.25, 0.4, (len(current), len(feature_names)))
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    reference.to_csv("data/processed/reference.csv", index=False)
    current.to_csv("data/processed/current.csv", index=False)
    print(json.dumps(detect_drift("data/processed/reference.csv", "data/processed/current.csv"), indent=2))


if __name__ == "__main__":
    main()

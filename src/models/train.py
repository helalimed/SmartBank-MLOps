import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import mlflow
import numpy as np
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.data.preprocessing import load_features, make_pipeline


def scores(model, X, y):
    probability = model.predict_proba(X)[:, 1]
    prediction = (probability >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, prediction, average="binary", zero_division=0
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pr_auc": float(average_precision_score(y, probability)),
        "confusion_matrix": confusion_matrix(y, prediction).tolist(),
    }


def main() -> None:
    params = yaml.safe_load(Path("params.yaml").read_text())
    X, y = load_features()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=params["test_size"], random_state=params["seed"], stratify=y
    )
    models = {
        "logistic_regression": LogisticRegression(max_iter=500, class_weight="balanced", random_state=params["seed"]),
        "random_forest": RandomForestClassifier(n_estimators=150, class_weight="balanced", n_jobs=-1, random_state=params["seed"]),
        "xgboost": XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.08, scale_pos_weight=max(1, int((y_train == 0).sum() / max(1, (y_train == 1).sum()))), eval_metric="logloss", random_state=params["seed"]),
    }
    mlflow.set_experiment("SmartBank-Fraud")
    results = {}
    best_name = None
    best_pr_auc = -1
    for name, classifier in models.items():
        model = make_pipeline(classifier)
        with mlflow.start_run(run_name=name):
            model.fit(X_train, y_train)
            metrics = scores(model, X_test, y_test)
            mlflow.log_params({"model": name})
            mlflow.log_metrics({key: value for key, value in metrics.items() if key != "confusion_matrix"})
            mlflow.sklearn.log_model(model, "model")
            results[name] = metrics
            if metrics["pr_auc"] > best_pr_auc:
                best_name, best_pr_auc = name, metrics["pr_auc"]
    model = make_pipeline(models[best_name])
    model.fit(X_train, y_train)
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/model.joblib")
    report = {"best_model": best_name, "threshold": params["threshold"], "results": results}
    Path("models/metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

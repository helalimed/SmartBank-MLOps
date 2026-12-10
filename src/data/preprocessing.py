from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]


def load_features(path: str = "data/raw/creditcard.csv") -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(path)
    missing = set(FEATURE_COLUMNS + ["Class"]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return frame[FEATURE_COLUMNS], frame["Class"].astype(int)


def make_pipeline(classifier):
    preprocessing = ColumnTransformer(
        [("scale", RobustScaler(), ["Time", "Amount"])],
        remainder="passthrough",
    )
    return Pipeline([("preprocessing", preprocessing), ("classifier", classifier)])

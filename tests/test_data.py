import pandas as pd

from src.data.preprocessing import load_features


def test_feature_loader(tmp_path):
    path = tmp_path / "creditcard.csv"
    columns = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount", "Class"]
    pd.DataFrame([[0.0] * len(columns)], columns=columns).to_csv(path, index=False)
    X, y = load_features(str(path))
    assert X.shape[1] == 30
    assert y.tolist() == [0]

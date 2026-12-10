from sklearn.dummy import DummyClassifier

from src.data.preprocessing import make_pipeline


def test_pipeline_accepts_transaction_features():
    import pandas as pd

    features = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]
    X = pd.DataFrame([[0.0] * 30], columns=features)
    pipeline = make_pipeline(DummyClassifier(strategy="constant", constant=0))
    pipeline.fit(X, [0])
    assert pipeline.predict(X).tolist() == [0]

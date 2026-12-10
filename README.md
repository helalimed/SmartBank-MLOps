# SmartBank MLOps

SmartBank is an end-to-end educational fraud detection platform based on the Kaggle Credit Card Fraud dataset.

## Architecture

```text
CSV dataset -> preprocessing -> model comparison -> MLflow
                                      |
                                      v
FastAPI + SQLite <- trained model -> Streamlit
                                      |
                                      v
                           drift report / retraining
```

The project compares Logistic Regression, Random Forest and XGBoost. It tracks experiments with MLflow, versions the data pipeline with DVC, exposes predictions through FastAPI, provides a Streamlit dashboard, and detects feature drift with statistical tests.

## Quick start (Windows)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/data/generate_dataset.py
python src/models/train.py
uvicorn api.main:app --reload
```

Open <http://127.0.0.1:8000/docs>.

Dashboard:

```powershell
streamlit run dashboard/app.py
```

Open <http://localhost:8501>.

## Docker

```powershell
docker compose up --build
```

API: <http://localhost:8000/docs>  
Dashboard: <http://localhost:8501>

## Kaggle real dataset

Configure Kaggle credentials, then:

```powershell
pip install kaggle
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw --unzip
python src/models/train.py
```

The dataset is excluded from Git. Never commit API keys or Kaggle credentials.

## Commands

```powershell
pytest -q
python src/monitoring/drift_detection.py
mlflow ui
dvc repro
```

The training command writes `models/model.joblib` and `models/metrics.json`. MLflow runs are saved locally in `mlruns/`.

## API example

```json
{
  "transaction_id": "demo-001",
  "fraud_probability": 0.87,
  "risk_level": "high",
  "prediction": "suspicious",
  "model_version": "local"
}
```

## Monitoring

The drift script compares a reference window with a simulated recent window using the Kolmogorov-Smirnov test. A drift alert requires investigation and label/metric validation before retraining or promotion. Drift does not automatically mean model degradation.

## Limitations

The default dataset is synthetic for reproducible demo setup. The Kaggle dataset should be used for the full portfolio demonstration. This project is educational and is not a certified or production banking system.

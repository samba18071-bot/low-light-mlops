import os
from pathlib import Path
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from src.data import load_data, split_data
from src.mlflow_utils import start_mlflow_run, log_training_summary

def train() -> Path:
    """Train a simple LogisticRegression model wrapped in a Scikit‑Learn Pipeline.

    The function:
    1. Loads the dataset via :func:`src.data.load_data`.
    2. Splits it into train / test sets *after* loading.
    3. Builds a ``Pipeline`` that scales features with ``StandardScaler`` and
       fits a ``LogisticRegression`` classifier.
    4. Logs parameters and metrics to an MLflow run using the helper utilities
       from ``src.mlflow_utils``.
    5. Persists the trained pipeline to ``models/model.pkl`` using ``joblib``.
    """
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, n_jobs=1)),
        ]
    )
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="weighted")

    # MLflow tracking – the utilities are assumed to be provided elsewhere.
    with start_mlflow_run() as run:
        log_training_summary(
            run,
            params={"model": "LogisticRegression", "scaler": "StandardScaler"},
            metrics={"accuracy": acc, "f1_weighted": f1},
        )

    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.pkl"
    joblib.dump(pipeline, model_path)
    return model_path

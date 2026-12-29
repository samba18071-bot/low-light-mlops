import os
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Environment variable can override the default location
DATA_PATH = os.getenv("DATA_PATH", "data/dataset.csv")

def load_data() -> pd.DataFrame:
    """Load a CSV dataset.

    The CSV must contain a column named ``target`` that holds the label.
    All other columns are treated as features.
    """
    path = Path(DATA_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found at {path}")
    return pd.read_csv(path)

def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Split a DataFrame into train / test sets.

    Returns ``X_train, X_test, y_train, y_test`` where ``X`` are feature
    columns and ``y`` is the ``target`` column.
    """
    if "target" not in df.columns:
        raise KeyError("The dataset must contain a 'target' column")
    X = df.drop(columns=["target"])
    y = df["target"]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

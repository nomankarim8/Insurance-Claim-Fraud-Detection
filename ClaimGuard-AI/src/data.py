import pandas as pd

from .config import DATA_RAW, RAW_CSV_NAME, TARGET_COL


class DataValidationError(ValueError):
    pass


def load_raw(path=None):
    path = path or DATA_RAW / RAW_CSV_NAME
    if not path.exists():
        raise DataValidationError(
            f"Dataset not found: {path}. Download the Kaggle file and place it as data/raw/fraud_oracle.csv."
        )
    df = pd.read_csv(path)
    if TARGET_COL not in df.columns:
        raise DataValidationError(f"Missing target column: {TARGET_COL}")
    if df[TARGET_COL].isna().any() or not set(df[TARGET_COL].dropna().unique()).issubset({0, 1}):
        raise DataValidationError("FraudFound_P must contain only 0 and 1")
    if df.duplicated().sum():
        df = df.drop_duplicates()
    return df


def dataset_summary(df):
    counts = df[TARGET_COL].value_counts().sort_index()
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "legitimate": int(counts.get(0, 0)),
        "fraud": int(counts.get(1, 0)),
        "fraud_percentage": float(counts.get(1, 0) / len(df) * 100),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows_removed": int(df.duplicated().sum()),
    }

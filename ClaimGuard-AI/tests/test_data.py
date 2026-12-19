import pandas as pd
from src.data import load_raw


def test_raw_dataset_schema():
    df = load_raw()
    assert len(df) == 15420
    assert "FraudFound_P" in df
    assert set(df["FraudFound_P"].unique()) == {0, 1}
    assert df.isna().sum().sum() == 0


def test_target_is_not_predictive_feature():
    df = load_raw()
    assert "FraudFound_P" not in __import__("src.config", fromlist=["EARLY_FEATURES"]).EARLY_FEATURES

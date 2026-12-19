from src.config import EARLY_FEATURES
from src.data import load_raw
from src.preprocessing import make_preprocessor


def test_preprocessor_accepts_unknown_categories():
    df = load_raw()
    X = df[EARLY_FEATURES].head(500)
    preprocessor = make_preprocessor(X)
    transformed = preprocessor.fit_transform(X)
    assert transformed.shape[0] == 500
    assert transformed.shape[1] > len(EARLY_FEATURES)

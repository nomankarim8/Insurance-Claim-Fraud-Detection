from src.pipeline import ClaimGuardPipeline
from src.data import load_raw


def test_single_and_batch_prediction():
    df = load_raw()
    pipeline = ClaimGuardPipeline()
    sample = df[pipeline.features].head(5)
    out = pipeline.predict(sample)
    assert len(out) == 5
    assert set(["fraud_probability", "legitimate_probability", "risk_decision", "conformal_set", "ood_flag"]).issubset(out.columns)
    assert out["fraud_probability"].between(0, 1).all()
    assert out["legitimate_probability"].between(0, 1).all()

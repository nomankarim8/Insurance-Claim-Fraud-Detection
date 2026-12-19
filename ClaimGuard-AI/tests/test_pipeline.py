from src.pipeline import ClaimGuardPipeline


def test_pipeline_artifacts_load():
    pipeline = ClaimGuardPipeline()
    assert pipeline.features
    assert 0 <= pipeline.threshold <= 1

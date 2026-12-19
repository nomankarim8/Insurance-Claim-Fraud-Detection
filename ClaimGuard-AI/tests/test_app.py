from pathlib import Path


def test_all_app_pages_exist():
    root = Path(__file__).resolve().parents[1]
    expected = [
        "home.py", "1_Predict.py", "2_Batch_CSV.py", "3_Results.py",
        "4_Robustness_Lab.py", "5_Claim_Explorer.py",
    ]
    view_dir = root / "app" / "views"
    assert all((view_dir / name).exists() for name in expected)

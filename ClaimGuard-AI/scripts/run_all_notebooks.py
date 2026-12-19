import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NOTEBOOKS = [
    "00_dataset_acquisition.ipynb",
    "01_data_audit.ipynb",
    "02_exploratory_data_analysis.ipynb",
    "03_preprocessing_and_data_splitting.ipynb",
    "04_baseline_models.ipynb",
    "05_model_comparison.ipynb",
    "06_hyperparameter_tuning.ipynb",
    "07_calibration_and_threshold_selection.ipynb",
    "08_conformal_and_ood_detection.ipynb",
    "09_shap_explainability.ipynb",
    "10_robustness_experiments.ipynb",
    "11_fairness_and_temporal_analysis.ipynb",
    "12_final_test_evaluation.ipynb",
    "13_claim_prediction_demo.ipynb",
]

executor = ExecutePreprocessor(timeout=600, kernel_name="python3")
for name in NOTEBOOKS:
    path = ROOT / "notebooks" / name
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as f:
        notebook = nbformat.read(f, as_version=4)
    executor.preprocess(notebook, {"metadata": {"path": str(ROOT)}})
    with path.open("w", encoding="utf-8") as f:
        nbformat.write(notebook, f)
    print(f"executed {name}")

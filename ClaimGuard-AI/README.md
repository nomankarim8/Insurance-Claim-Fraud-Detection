# ClaimGuard AI

**Explainable, calibrated and uncertainty-aware insurance claim fraud-risk screening**

![Streamlit](https://img.shields.io/badge/Streamlit-1.60-FF4B4B)
![Python](https://img.shields.io/badge/Python-3.13+-3776AB)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E)

## Overview

ClaimGuard AI analyzes historical vehicle insurance claims and estimates a calibrated probability of fraud risk. It provides a conformal prediction set, out-of-distribution alerts, permutation-based feature importance, batch inference and explicit human-review routing.

**This is a research and educational prototype. It does not prove fraud or establish legal liability.**

## Dataset

- Primary Kaggle dataset: `shivamb/vehicle-claim-fraud-detection`
- Verified size: 15,420 records and 33 columns
- Target: `FraudFound_P`
- Fraud: 923 records; legitimate: 14,497
- Dataset limitation: historical claims from the 1990s

## Application pages

1. Home — dataset and system overview
2. Predict — single-claim screening
3. Batch CSV — upload and downloadable results
4. Results — model, calibration, uncertainty, fairness and robustness evidence
5. Robustness Lab — controlled synthetic perturbations
6. Claim Explorer — filterable historical analysis

## Installation

```bash
cd "ClaimGuard-AI"
python -m pip install -r requirements.txt
```

Place the CSV at:

```text
data/raw/fraud_oracle.csv
```

Kaggle CLI:

```bash
kaggle datasets download -d shivamb/vehicle-claim-fraud-detection -p data/raw --unzip
```

## Run

```bash
python scripts/train_pipeline.py
python -m pytest tests -q
python scripts/run_all_notebooks.py
python scripts/build_report.py
python presentation/build_slides.py
streamlit run app/app.py
```

## Results summary

Final held-out metrics are generated in `reports/results/final_test_results.json`. They are loaded directly by the dashboard and report; no result is manually invented in the UI.

## Architecture

```text
app/        Streamlit pages and shared visual system
src/        data, preprocessing, training, calibration, conformal, OOD and pipeline
scripts/    training, notebook execution and reporting
notebooks/  14-stage reproducible research workflow
reports/    results, figures, Markdown and PDF report
presentation/ proposal and final slides
tests/      data, preprocessing, pipeline and application tests
```

## Leakage and fairness

- `PolicyNumber` and `RepNumber` are excluded
- Sensitive attributes are excluded from default production features
- Sex and age are evaluated only post-hoc for fairness auditing
- Validation-A is used for calibration
- Validation-B is used for threshold, conformal and OOD decisions
- The test set is evaluated only at final evaluation

## References

- Kaggle dataset: https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection
- Scikit-learn documentation: https://scikit-learn.org/
- Platt, J. (1999). Probabilistic outputs for support vector machines.
- Vovk, V., Gammerman, A., Shafer, G. (2005). Algorithmic Learning in a Random World.
- Lundberg & Lee (2017). A Unified Approach to Interpreting Model Predictions.

## Limitations

The historical 1990s dataset must not be assumed to represent modern fraud patterns. External validation, bias review, legal review and insurer governance are required before any operational use.

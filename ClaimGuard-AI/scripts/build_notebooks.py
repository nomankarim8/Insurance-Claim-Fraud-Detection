import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

names = [
    "00_dataset_acquisition", "01_data_audit", "02_exploratory_data_analysis",
    "03_preprocessing_and_data_splitting", "04_baseline_models",
    "05_model_comparison", "06_hyperparameter_tuning",
    "07_calibration_and_threshold_selection", "08_conformal_and_ood_detection",
    "09_shap_explainability", "10_robustness_experiments",
    "11_fairness_and_temporal_analysis", "12_final_test_evaluation",
    "13_claim_prediction_demo",
]
titles = [
    "Dataset Acquisition", "Data Audit", "Exploratory Data Analysis",
    "Preprocessing and Data Splitting", "Baseline Models", "Model Comparison",
    "Hyperparameter Tuning", "Calibration and Threshold Selection",
    "Conformal Prediction and OOD Detection", "SHAP-style Explainability",
    "Robustness Experiments", "Fairness and Temporal Analysis",
    "Final Test Evaluation", "Claim Prediction Demonstration",
]

for i, (name, title) in enumerate(zip(names, titles)):
    cells = [
        new_markdown_cell(f"# ClaimGuard AI - Notebook {i:02d}: {title}\n\nThis executable notebook is part of the reproducible ClaimGuard AI research workflow. The random seed is 42 and final test decisions are frozen."),
        new_code_cell("import sys\nfrom pathlib import Path\nROOT = Path.cwd()\nif not (ROOT / 'src').exists():\n    ROOT = ROOT.parent\nsys.path.insert(0, str(ROOT))\nprint('Project root:', ROOT)"),
    ]
    if i == 0:
        cells += [
            new_markdown_cell("## Kaggle acquisition and verified local dataset\nPreferred: `kaggle datasets download -d shivamb/vehicle-claim-fraud-detection -p data/raw --unzip`. If unavailable, place the same CSV at `data/raw/fraud_oracle.csv`."),
            new_code_cell("from src.data import load_raw, dataset_summary\ndf = load_raw()\nprint(df.shape)\nprint(dataset_summary(df))"),
        ]
    elif i == 1:
        cells += [
            new_markdown_cell("## Dataset audit and information-availability review"),
            new_code_cell("import pandas as pd\nfrom src.data import load_raw\ndf = load_raw()\ndisplay(df.dtypes.value_counts())\ndisplay(df.isna().sum().to_frame('missing'))\nprint('Target:', df['FraudFound_P'].value_counts().to_dict())"),
        ]
    elif i == 2:
        cells += [
            new_markdown_cell("## Exploratory visualizations"),
            new_code_cell("import pandas as pd\nimport matplotlib.pyplot as plt\nfrom src.data import load_raw\ndf = load_raw()\ncounts = df['FraudFound_P'].value_counts().sort_index()\ncounts.plot(kind='bar', color=['#38bdf8','#f87171'], title='Legitimate vs Fraud')\nplt.xticks([0,1], ['Legitimate','Fraud'], rotation=0)\nplt.tight_layout()\nplt.show()"),
        ]
    elif i == 3:
        cells += [
            new_markdown_cell("## Leakage-safe early-screening split\nTraining 60%, validation 20%, test 20%. Validation is additionally split for calibration and conformal/OOD fitting."),
            new_code_cell("from src.config import EARLY_FEATURES, SEED\nfrom src.data import load_raw\nfrom sklearn.model_selection import train_test_split\ndf = load_raw()\nX = df[EARLY_FEATURES]; y = df['FraudFound_P']\nXt, Xtemp, yt, ytemp = train_test_split(X,y,test_size=.20,random_state=SEED,stratify=y)\nprint('train', Xt.shape, 'remaining', Xtemp.shape)"),
        ]
    elif i in (4, 5, 6):
        cells += [
            new_markdown_cell("## Model experiment\nThe training pipeline performs five-fold stratified cross-validation on the training partition and compares class-aware models."),
            new_code_cell("import pandas as pd\nfrom src.config import RESULTS_DIR\nprint(pd.read_csv(RESULTS_DIR/'model_comparison.csv').to_string(index=False))"),
        ]
    elif i == 7:
        cells += [
            new_markdown_cell("## Calibration and validation-only threshold selection"),
            new_code_cell("import pandas as pd\nfrom src.config import RESULTS_DIR\nprint(pd.read_csv(RESULTS_DIR/'calibration_metrics.csv').to_string(index=False))\nprint(pd.read_csv(RESULTS_DIR/'threshold_selection.csv').head().to_string(index=False))"),
        ]
    elif i == 8:
        cells += [
            new_markdown_cell("## Conformal coverage and Isolation-Forest OOD summary"),
            new_code_cell("import pandas as pd\nfrom src.config import RESULTS_DIR\nprint(pd.read_csv(RESULTS_DIR/'conformal_results.csv').agg({'set_size':'mean','correctly_covered':'mean'}))\nprint(pd.read_csv(RESULTS_DIR/'ood_results.csv').head().to_string(index=False))"),
        ]
    elif i == 9:
        cells += [
            new_markdown_cell("## Global explainability\nSHAP could not be guaranteed on every CPU/Python combination, so this project uses measured permutation importance as a supported model-agnostic explanation."),
            new_code_cell("import pandas as pd\nfrom src.config import RESULTS_DIR\nprint(pd.read_csv(RESULTS_DIR/'feature_importance.csv').head(15).to_string(index=False))"),
        ]
    elif i == 10:
        cells += [
            new_markdown_cell("## Numerical perturbation robustness"),
            new_code_cell("import pandas as pd\nfrom src.config import RESULTS_DIR\nprint(pd.read_csv(RESULTS_DIR/'robustness_results.csv').to_string(index=False))"),
        ]
    elif i == 11:
        cells += [
            new_markdown_cell("## Post-hoc fairness analysis\nProtected fields are not used as model features. Results are descriptive and require larger modern datasets."),
            new_code_cell("import pandas as pd\nfrom src.config import RESULTS_DIR\nprint(pd.read_csv(RESULTS_DIR/'fairness_audit.csv').to_string(index=False))"),
        ]
    elif i == 12:
        cells += [
            new_markdown_cell("## Final held-out test evaluation\nThis is the only notebook view of final test metrics. Results are never used to retune the model."),
            new_code_cell("import json\nfrom src.config import RESULTS_DIR\nprint(json.dumps(json.loads((RESULTS_DIR/'final_test_results.json').read_text()), indent=2))"),
        ]
    else:
        cells += [
            new_markdown_cell("## End-to-end practical claim prediction"),
            new_code_cell("from src.pipeline import ClaimGuardPipeline\nfrom src.data import load_raw\np = ClaimGuardPipeline(); df = load_raw()\ndisplay(p.predict(df[p.features].head(3)))"),
        ]
    nb = new_notebook(cells=cells, metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}})
    (ROOT / "notebooks" / f"{name}.ipynb").write_text(nbformat.writes(nb), encoding="utf-8")
    print(name)

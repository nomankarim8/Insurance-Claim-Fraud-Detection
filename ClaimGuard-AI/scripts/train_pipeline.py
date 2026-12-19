import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    confusion_matrix, precision_recall_curve, roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C
from src.data import load_raw, dataset_summary
from src.preprocessing import make_preprocessor
from src.calibration import Calibrator, brier, ece
from src.conformal import SplitConformal
from src.ood import ClaimOOD
from src.evaluation import classification_metrics

plt.style.use("dark_background")
C.ensure_dirs()
df = load_raw()
summary = dataset_summary(df)

with (C.RESULTS_DIR / "dataset_summary.json").open("w") as f:
    json.dump(summary, f, indent=2)

audit = pd.DataFrame({
    "column": df.columns,
    "dtype": df.dtypes.astype(str),
    "missing": df.isna().sum(),
    "unique": df.nunique(),
})
audit.to_csv(C.RESULTS_DIR / "data_audit.csv", index=False)
feature_availability = []
for column in df.columns:
    if column in C.IDENTIFIER_COLS:
        availability = "Identifier / excluded"
        rationale = "PolicyNumber and RepNumber are excluded to avoid direct and investigator-specific shortcut learning."
    elif column in C.SENSITIVE_COLS:
        availability = "Protected / post-hoc audit"
        rationale = "Not used in default production features; retained only for fairness audit."
    elif column in C.RETROSPECTIVE_ONLY:
        availability = "Retrospective / scenario B"
        rationale = "May become available after investigation or claim processing."
    elif column == C.TARGET_COL:
        availability = "Label / excluded from features"
        rationale = "Used only for supervised training and final labelled evaluation."
    elif column in C.EARLY_FEATURES:
        availability = "Early screening / scenario A"
        rationale = "Reasonably available during initial claim screening."
    else:
        availability = "Review required"
        rationale = "Not included in the default early-screening feature set."
    feature_availability.append({"column": column, "availability": availability, "rationale": rationale})
pd.DataFrame(feature_availability).to_csv(C.RESULTS_DIR / "feature_availability.csv", index=False)
pd.DataFrame({
    "class": ["Legitimate", "Fraud"],
    "count": [summary["legitimate"], summary["fraud"]],
}).to_csv(C.RESULTS_DIR / "class_distribution.csv", index=False)

X = df[C.EARLY_FEATURES]
y = df[C.TARGET_COL].astype(int)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=C.TEST_SIZE, random_state=C.SEED, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=C.SEED, stratify=y_temp
)
X_val_a, X_val_b, y_val_a, y_val_b = train_test_split(
    X_val, y_val, test_size=0.50, random_state=C.SEED, stratify=y_val
)

models = {
    "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1500, random_state=C.SEED),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=C.SEED, n_jobs=-1),
    "Extra Trees": ExtraTreesClassifier(n_estimators=300, class_weight="balanced", random_state=C.SEED, n_jobs=-1),
    "HistGradientBoosting": HistGradientBoostingClassifier(random_state=C.SEED, max_iter=200, learning_rate=0.08),
}

cv = StratifiedKFold(n_splits=C.CV_FOLDs if hasattr(C, "CV_FOLDs") else C.CV_FOLDS, shuffle=True, random_state=C.SEED)
comparison = []
pipelines = {}
for name, estimator in models.items():
    pipe = Pipeline([("preprocessor", make_preprocessor(X_train)), ("classifier", estimator)])
    scores = cross_validate(
        pipe, X_train, y_train, cv=cv,
        scoring={"precision": "precision", "recall": "recall", "f1": "f1",
                 "roc_auc": "roc_auc", "pr_auc": "average_precision",
                 "balanced_accuracy": "balanced_accuracy"},
        n_jobs=-1,
    )
    row = {"model": name}
    for metric in ("precision", "recall", "f1", "roc_auc", "pr_auc", "balanced_accuracy"):
        row[f"cv_{metric}_mean"] = float(scores[f"test_{metric}"].mean())
        row[f"cv_{metric}_std"] = float(scores[f"test_{metric}"].std())
    comparison.append(row)
    pipe.fit(X_train, y_train)
    pipelines[name] = pipe

comparison_df = pd.DataFrame(comparison).sort_values("cv_pr_auc_mean", ascending=False)
comparison_df.to_csv(C.RESULTS_DIR / "model_comparison.csv", index=False)

best_name = str(comparison_df.iloc[0]["model"])
best_pipe = pipelines[best_name]
joblib.dump(best_pipe, C.MODELS_DIR / "best_model.joblib")

raw_val_a = best_pipe.predict_proba(X_val_a)[:, 1]
platt = Calibrator("platt").fit(raw_val_a, y_val_a)
joblib.dump(platt, C.MODELS_DIR / "calibrator.joblib")
raw_val_b = best_pipe.predict_proba(X_val_b)[:, 1]
cal_val_b = platt.predict(raw_val_b)

# F2 threshold from validation-B only
precision, recall, thresholds = precision_recall_curve(y_val_b, cal_val_b)
f2_thresholds = []
for t in thresholds:
    pred = (cal_val_b >= t).astype(int)
    tp = ((pred == 1) & (y_val_b == 1)).sum()
    fp = ((pred == 1) & (y_val_b == 0)).sum()
    fn = ((pred == 0) & (y_val_b == 1)).sum()
    f2 = (5 * tp) / (5 * tp + 4 * fp + fn) if (5 * tp + 4 * fp + fn) else 0
    f2_thresholds.append((float(t), float(f2)))
threshold, f2 = max(f2_thresholds, key=lambda x: x[1])
joblib.dump(threshold, C.MODELS_DIR / "threshold.joblib")

conformal = SplitConformal(C.CONFORMAL_ALPHA).fit(cal_val_b, y_val_b)
joblib.dump(conformal, C.MODELS_DIR / "conformal.joblib")

preprocessor = best_pipe.named_steps["preprocessor"]
X_train_transformed = preprocessor.transform(X_train)
ood = ClaimOOD(seed=C.SEED).fit(X_train_transformed)
joblib.dump(ood, C.MODELS_DIR / "ood.joblib")
joblib.dump(C.EARLY_FEATURES, C.MODELS_DIR / "feature_config.joblib")

# Final test evaluation only in this training script
raw_test = best_pipe.predict_proba(X_test)[:, 1]
cal_test = platt.predict(raw_test)
final_metrics = classification_metrics(y_test, cal_test, threshold)
sets = conformal.predict_sets(cal_test)
ood_flags = ood.is_ood(preprocessor.transform(X_test))
decisions = []
for p, s, o in zip(cal_test, sets, ood_flags):
    if o or s.sum() == 0:
        decisions.append("Unknown")
    elif s.sum() == 2:
        decisions.append("Needs Manual Review")
    else:
        decisions.append("High Risk" if s[1] else "Low Risk")
final_metrics.update({
    "conformal_coverage": float(conformal.coverage(cal_test, y_test)),
    "conformal_mean_set_size": float(sets.sum(axis=1).mean()),
    "ood_alert_fraction": float(np.mean(ood_flags)),
    "risk_distribution": pd.Series(decisions).value_counts().to_dict(),
})
with (C.RESULTS_DIR / "final_test_results.json").open("w") as f:
    json.dump(final_metrics, f, indent=2)

platt_raw = best_pipe.predict_proba(X_val_a)[:, 1]
platt_cal = platt.predict(platt_raw)
calibration_metrics = {
    "method": "platt",
    "brier_uncalibrated": brier(y_val_a, platt_raw),
    "ece_uncalibrated": ece(y_val_a, platt_raw),
    "brier_calibrated": brier(y_val_a, platt_cal),
    "ece_calibrated": ece(y_val_a, platt_cal),
}
pd.DataFrame([calibration_metrics]).to_csv(C.RESULTS_DIR / "calibration_metrics.csv", index=False)

threshold_rows = []
for t in np.linspace(0.05, 0.95, 19):
    metrics = classification_metrics(y_val_b, cal_val_b, t)
    threshold_rows.append(metrics)
pd.DataFrame(threshold_rows).to_csv(C.RESULTS_DIR / "threshold_selection.csv", index=False)

# Permutation feature importance
perm = permutation_importance(best_pipe, X_val_b, y_val_b, n_repeats=5,
                              random_state=C.SEED, scoring="average_precision")
feature_importance = pd.DataFrame({
    "feature": X_val_b.columns,
    "importance": perm.importances_mean,
    "std": perm.importances_std,
}).sort_values("importance", ascending=False)
feature_importance.to_csv(C.RESULTS_DIR / "feature_importance.csv", index=False)

# Fairness audit using protected fields only for post-hoc evaluation
test_indices = X_test.index
fair_rows = []
for group_col in ("Sex", "AgeOfPolicyHolder"):
    for group, idx in df.loc[test_indices].groupby(group_col).groups.items():
        local_idx = list(idx)
        mask = X_test.index.isin(local_idx)
        if mask.sum() < 10:
            continue
        local_p = cal_test[mask]
        local_y = y_test.loc[X_test.index[mask]]
        local = classification_metrics(local_y, local_p, threshold)
        fair_rows.append({
            "protected_attribute": group_col,
            "group": str(group),
            "support": int(mask.sum()),
            "precision": local["precision"],
            "recall": local["recall"],
            "f1": local["f1"],
            "selection_rate": float(np.mean(local_p >= threshold)),
        })
pd.DataFrame(fair_rows).to_csv(C.RESULTS_DIR / "fairness_audit.csv", index=False)

# Robustness perturbation on validation-B only
robust_rows = []
for noise in (0.0, 0.01, 0.05, 0.10, 0.20):
    perturbed = X_val_b.copy()
    for c in perturbed.select_dtypes(include=["number"]):
        if c in ("Year", "WeekOfMonth", "WeekOfMonthClaimed"):
            continue
        std = perturbed[c].std() or 1.0
        perturbed[c] = perturbed[c] + np.random.default_rng(C.SEED).normal(0, noise * std, len(perturbed))
    p = platt.predict(best_pipe.predict_proba(perturbed)[:, 1])
    baseline = (cal_val_b >= threshold).astype(int)
    flipped = np.mean(((p >= threshold).astype(int) != baseline))
    ood_transformed = preprocessor.transform(perturbed)
    robust_rows.append({
        "noise_fraction": noise,
        "prediction_flip_rate": float(flipped),
        "mean_fraud_probability": float(p.mean()),
        "ood_alert_fraction": float(ood.is_ood(ood_transformed).mean()),
    })
pd.DataFrame(robust_rows).to_csv(C.RESULTS_DIR / "robustness_results.csv", index=False)

# Conformal and OOD result summaries
pd.DataFrame({
    "set_size": sets.sum(axis=1),
    "correctly_covered": [bool(sets[i, y_test.iloc[i]]) for i in range(len(y_test))],
}).to_csv(C.RESULTS_DIR / "conformal_results.csv", index=False)
pd.DataFrame({
    "ood_score": ood.score(preprocessor.transform(X_test)),
    "ood_flag": ood_flags,
}).to_csv(C.RESULTS_DIR / "ood_results.csv", index=False)

# Reproducible plots
sns.set_theme(style="dark")
fig, ax = plt.subplots(figsize=(8, 5))
sns.countplot(data=df, x=C.TARGET_COL, hue=C.TARGET_COL, ax=ax,
              palette=["#38bdf8", "#f87171"], legend=False)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Legitimate", "Fraud"])
ax.set_title("Claim class distribution")
fig.tight_layout()
fig.savefig(C.FIG_DIR / "dataset_class_distribution.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5))
comparison_df.sort_values("cv_pr_auc_mean").plot(
    x="model", y="cv_pr_auc_mean", kind="barh", ax=ax, legend=False, color="#38bdf8"
)
ax.set_xlabel("Cross-validation PR-AUC")
ax.set_title("Model comparison")
fig.tight_layout()
fig.savefig(C.FIG_DIR / "model_comparison.png", dpi=180)
plt.close(fig)

cm = confusion_matrix(y_test, (cal_test >= threshold).astype(int))
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Legitimate", "Fraud"], yticklabels=["Legitimate", "Fraud"], ax=ax)
ax.set_title("Final test confusion matrix")
fig.tight_layout()
fig.savefig(C.FIG_DIR / "final_confusion_matrix.png", dpi=180)
plt.close(fig)

precision, recall, _ = precision_recall_curve(y_test, cal_test)
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(recall, precision, color="#38bdf8", lw=2)
ax.set(title="Precision-Recall curve", xlabel="Recall", ylabel="Precision")
fig.tight_layout()
fig.savefig(C.FIG_DIR / "precision_recall_curve.png", dpi=180)
plt.close(fig)

fpr, tpr, _ = roc_curve(y_test, cal_test)
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(fpr, tpr, color="#22d3ee", lw=2)
ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
ax.set(title="ROC curve", xlabel="False Positive Rate", ylabel="True Positive Rate")
fig.tight_layout()
fig.savefig(C.FIG_DIR / "roc_curve.png", dpi=180)
plt.close(fig)

print(json.dumps({"best_model": best_name, "threshold": threshold, "final_metrics": final_metrics}, indent=2))

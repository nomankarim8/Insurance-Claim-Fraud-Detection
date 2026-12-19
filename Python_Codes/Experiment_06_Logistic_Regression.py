"""Experiment 06: Logistic Regression classification on Breast Cancer Wisconsin data."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
OUTPUT_DIR = BASE_DIR / "Output_Screenshots" / "Experiment_06"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("EXPERIMENT 06 - LOGISTIC REGRESSION")
data = load_breast_cancer(as_frame=True)
X = data.data
# Convert scikit-learn target into a named categorical series for readable reporting.
y = data.target
print("Dataset: Breast Cancer Wisconsin (Diagnostic), {} samples, {} numeric features.".format(*X.shape))
print("Class mapping:", dict(enumerate(data.target_names)))
print("Class counts:\n", y.map(dict(enumerate(data.target_names))).value_counts().to_string())
print("Missing feature values:", int(X.isna().sum().sum()))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
model = Pipeline([
    ("scaler", StandardScaler()),
    ("logistic_regression", LogisticRegression(max_iter=3000, random_state=42))
])
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

print("\nTrain samples: {} | Test samples: {}".format(len(X_train), len(X_test)))
print("Accuracy : {:.4f}".format(accuracy_score(y_test, y_pred)))
print("Precision: {:.4f}".format(precision_score(y_test, y_pred, zero_division=0)))
print("Recall   : {:.4f}".format(recall_score(y_test, y_pred, zero_division=0)))
print("F1-score : {:.4f}".format(f1_score(y_test, y_pred, zero_division=0)))
print("\nConfusion matrix (rows=actual, columns=predicted):\n", cm)
print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=data.target_names, digits=4))

fig, ax = plt.subplots(figsize=(6.5, 5.2))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=data.target_names, yticklabels=data.target_names, ax=ax)
ax.set_title("Logistic Regression Confusion Matrix")
ax.set_xlabel("Predicted class")
ax.set_ylabel("Actual class")
fig.tight_layout()
cm_path = OUTPUT_DIR / "Experiment_06_Logistic_Confusion_Matrix.png"
fig.savefig(cm_path, dpi=180, bbox_inches="tight")

# Absolute standardized coefficients show which inputs have stronger linear influence.
coefs = model.named_steps["logistic_regression"].coef_[0]
importance = pd.Series(np.abs(coefs), index=X.columns).sort_values(ascending=False).head(10).sort_values()
fig, ax = plt.subplots(figsize=(8, 5.2))
importance.plot(kind="barh", ax=ax)
ax.set_title("Top 10 Logistic Regression Coefficient Magnitudes")
ax.set_xlabel("Absolute coefficient (standardized features)")
ax.set_ylabel("Feature")
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
importance_path = OUTPUT_DIR / "Experiment_06_Logistic_Top_Coefficients.png"
fig.savefig(importance_path, dpi=180, bbox_inches="tight")
print(f"\nSaved confusion matrix: {cm_path.relative_to(BASE_DIR)}")
print(f"Saved coefficient plot: {importance_path.relative_to(BASE_DIR)}")
print("\nResult: Logistic Regression learned a binary decision function from scaled diagnostic measurements. Metrics summarize performance on held-out data; this educational model is not a medical diagnostic device.")

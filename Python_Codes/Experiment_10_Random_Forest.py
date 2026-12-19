"""Experiment 10: Random Forest ensemble classification on Breast Cancer data."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
OUTPUT_DIR = BASE_DIR / "Output_Screenshots" / "Experiment_10"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("EXPERIMENT 10 - RANDOM FOREST CLASSIFICATION")
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target
print("Dataset: Breast Cancer Wisconsin (Diagnostic), {} samples and {} features.".format(*X.shape))
print("Class mapping:", dict(enumerate(data.target_names)))
print("Class counts:\n", y.map(dict(enumerate(data.target_names))).value_counts().to_string())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
model = RandomForestClassifier(
    n_estimators=300, criterion="gini", max_features="sqrt",
    random_state=42, n_jobs=-1
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
print("\nModel: 300 trees, max_features='sqrt', random_state=42")
print("Train samples: {} | Test samples: {}".format(len(X_train), len(X_test)))
print("Accuracy : {:.4f}".format(accuracy_score(y_test, y_pred)))
print("Precision: {:.4f}".format(precision_score(y_test, y_pred, zero_division=0)))
print("Recall   : {:.4f}".format(recall_score(y_test, y_pred, zero_division=0)))
print("F1-score : {:.4f}".format(f1_score(y_test, y_pred, zero_division=0)))
print("Confusion matrix:\n", cm)
print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=data.target_names, digits=4))

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=data.target_names, yticklabels=data.target_names, ax=axes[0])
axes[0].set_title("Random Forest Confusion Matrix")
axes[0].set_xlabel("Predicted class")
axes[0].set_ylabel("Actual class")
feature_importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(12).sort_values()
feature_importance.plot(kind="barh", ax=axes[1])
axes[1].set_title("Top 12 Feature Importances")
axes[1].set_xlabel("Mean decrease in impurity")
axes[1].set_ylabel("Feature")
axes[1].grid(axis="x", alpha=0.25)
fig.tight_layout()
plot_path = OUTPUT_DIR / "Experiment_10_Random_Forest_Results.png"
fig.savefig(plot_path, dpi=180, bbox_inches="tight")
print("\nTop five features by impurity importance:\n", feature_importance.sort_values(ascending=False).head(5).round(4).to_string())
print(f"\nSaved visualization: {plot_path.relative_to(BASE_DIR)}")
print("\nResult: Random Forest combined many randomized decision trees. Feature importance is a model-based ranking, not proof that a feature causes the target outcome.")

"""Experiment 08: RBF Support Vector Machine on two Iris measurements."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
OUTPUT_DIR = BASE_DIR / "Output_Screenshots" / "Experiment_08"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("EXPERIMENT 08 - SUPPORT VECTOR MACHINE (SVM)")
data = load_iris(as_frame=True)
# Two petal measurements allow a clear two-dimensional decision-boundary plot.
X = data.data[["petal length (cm)", "petal width (cm)"]]
y = data.target
print("Dataset: Iris ({} samples). Selected features: {}.".format(len(X), list(X.columns)))
print("Kernel: RBF (radial basis function), C=1.0, gamma='scale'.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=1.0, gamma="scale"))
])
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
print("\nTrain samples: {} | Test samples: {}".format(len(X_train), len(X_test)))
print("Accuracy : {:.4f}".format(accuracy_score(y_test, y_pred)))
print("Precision: {:.4f}".format(precision_score(y_test, y_pred, average="weighted", zero_division=0)))
print("Recall   : {:.4f}".format(recall_score(y_test, y_pred, average="weighted", zero_division=0)))
print("F1-score : {:.4f}".format(f1_score(y_test, y_pred, average="weighted", zero_division=0)))
print("Confusion matrix:\n", cm)
print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=data.target_names, digits=4))

# Confusion matrix.
fig, ax = plt.subplots(figsize=(6.2, 5.0))
sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", cbar=False,
            xticklabels=data.target_names, yticklabels=data.target_names, ax=ax)
ax.set_title("SVM Confusion Matrix (RBF Kernel)")
ax.set_xlabel("Predicted class")
ax.set_ylabel("Actual class")
fig.tight_layout()
cm_path = OUTPUT_DIR / "Experiment_08_SVM_Confusion_Matrix.png"
fig.savefig(cm_path, dpi=180, bbox_inches="tight")

# Decision regions are drawn in original feature units; Pipeline scales each point internally.
x_min, x_max = X.iloc[:, 0].min() - 0.5, X.iloc[:, 0].max() + 0.5
y_min, y_max = X.iloc[:, 1].min() - 0.5, X.iloc[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 350), np.linspace(y_min, y_max, 350))
grid = np.c_[xx.ravel(), yy.ravel()]
grid_frame = __import__("pandas").DataFrame(grid, columns=X.columns)
regions = model.predict(grid_frame).reshape(xx.shape)
fig, ax = plt.subplots(figsize=(8, 5.8))
ax.contourf(xx, yy, regions, alpha=0.22, cmap="viridis", levels=np.arange(-0.5, 3.5, 1))
scatter = ax.scatter(X_test.iloc[:, 0], X_test.iloc[:, 1], c=y_test, cmap="viridis", edgecolor="black", s=55, label="Test samples")
ax.set_title("SVM RBF Decision Regions (Test Samples)")
ax.set_xlabel("Petal length (cm)")
ax.set_ylabel("Petal width (cm)")
handles, _ = scatter.legend_elements()
ax.legend(handles, list(data.target_names), title="Actual species")
fig.tight_layout()
boundary_path = OUTPUT_DIR / "Experiment_08_SVM_Decision_Boundary.png"
fig.savefig(boundary_path, dpi=180, bbox_inches="tight")
print(f"\nSaved confusion matrix: {cm_path.relative_to(BASE_DIR)}")
print(f"Saved decision boundary: {boundary_path.relative_to(BASE_DIR)}")
print("\nResult: The scaled RBF-SVM learned nonlinear class boundaries from two petal features. The two-dimensional view supports interpretation; it does not represent a model trained on all four Iris features.")

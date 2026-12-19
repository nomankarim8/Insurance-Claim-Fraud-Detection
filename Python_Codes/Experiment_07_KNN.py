"""Experiment 07: K-Nearest Neighbors classification on the Iris dataset."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
OUTPUT_DIR = BASE_DIR / "Output_Screenshots" / "Experiment_07"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("EXPERIMENT 07 - K-NEAREST NEIGHBORS (KNN)")
data = load_iris(as_frame=True)
X, y = data.data, data.target
print("Dataset: Iris ({} samples, {} features, {} classes).".format(X.shape[0], X.shape[1], len(data.target_names)))
print("Features:", list(X.columns))
print("Class counts:", dict(zip(data.target_names, np.bincount(y))))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
# Select k using cross-validation on training data only (not the final test set).
k_values = range(1, 16)
cv_means = []
for k in k_values:
    candidate = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k))
    ])
    scores = cross_val_score(candidate, X_train, y_train, cv=5, scoring="accuracy")
    cv_means.append(scores.mean())
best_k = list(k_values)[int(np.argmax(cv_means))]
print("\nCross-validation accuracy by k:")
for k, score in zip(k_values, cv_means):
    print("k={:2d}: {:.4f}".format(k, score))
print("Selected k = {} (highest mean 5-fold CV accuracy on training data).".format(best_k))

model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=best_k))
])
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
print("\nTest accuracy: {:.4f}".format(accuracy_score(y_test, y_pred)))
print("Confusion matrix:\n", cm)
print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=data.target_names, digits=4))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
axes[0].plot(list(k_values), cv_means, marker="o")
axes[0].axvline(best_k, linestyle="--", color="gray", label=f"Selected k={best_k}")
axes[0].set_title("5-Fold CV Accuracy vs Number of Neighbors")
axes[0].set_xlabel("Number of neighbors (k)")
axes[0].set_ylabel("Mean CV accuracy")
axes[0].set_xticks(list(k_values))
axes[0].legend()
axes[0].grid(True, alpha=0.25)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=data.target_names, yticklabels=data.target_names, ax=axes[1])
axes[1].set_title("KNN Confusion Matrix")
axes[1].set_xlabel("Predicted class")
axes[1].set_ylabel("Actual class")
fig.tight_layout()
plot_path = OUTPUT_DIR / "Experiment_07_KNN_CV_and_Confusion.png"
fig.savefig(plot_path, dpi=180, bbox_inches="tight")
print(f"\nSaved visualization: {plot_path.relative_to(BASE_DIR)}")
print("\nResult: KNN classified Iris samples using distances in standardized feature space. Small k values can be sensitive to noise; large k values smooth decision boundaries and may underfit.")

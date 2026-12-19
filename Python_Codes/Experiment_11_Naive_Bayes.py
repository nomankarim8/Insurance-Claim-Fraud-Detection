"""Experiment 11: Gaussian Naive Bayes classification on the Iris dataset."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

BASE_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
OUTPUT_DIR = BASE_DIR / "Output_Screenshots" / "Experiment_11"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("EXPERIMENT 11 - GAUSSIAN NAIVE BAYES")
data = load_iris(as_frame=True)
X, y = data.data, data.target
print("Dataset: Iris ({} samples, {} numerical features).".format(*X.shape))
print("Class counts:", dict(zip(data.target_names, np.bincount(y))))
print("GaussianNB is suitable for continuous features modeled with class-conditional Gaussian distributions.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
model = GaussianNB(var_smoothing=1e-9)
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

sample = X_test.iloc[[0]]
probabilities = model.predict_proba(sample)[0]
print("\nExample sample feature values:\n", sample.round(2).to_string(index=False))
print("Predicted class:", data.target_names[model.predict(sample)[0]])
print("Posterior class probabilities:", dict(zip(data.target_names, np.round(probabilities, 4))))

fig, ax = plt.subplots(figsize=(6.4, 5.0))
sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges", cbar=False,
            xticklabels=data.target_names, yticklabels=data.target_names, ax=ax)
ax.set_title("Gaussian Naive Bayes Confusion Matrix")
ax.set_xlabel("Predicted class")
ax.set_ylabel("Actual class")
fig.tight_layout()
plot_path = OUTPUT_DIR / "Experiment_11_Naive_Bayes_Confusion_Matrix.png"
fig.savefig(plot_path, dpi=180, bbox_inches="tight")
print(f"\nSaved visualization: {plot_path.relative_to(BASE_DIR)}")
print("\nResult: Gaussian Naive Bayes used Bayes' theorem and the conditional-independence assumption to estimate class probabilities. The assumption is an approximation for real datasets.")

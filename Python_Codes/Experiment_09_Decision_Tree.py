"""Experiment 09: Decision Tree classifier on the Iris dataset."""
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

BASE_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
OUTPUT_DIR = BASE_DIR / "Output_Screenshots" / "Experiment_09"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("EXPERIMENT 09 - DECISION TREE CLASSIFICATION")
data = load_iris(as_frame=True)
X, y = data.data, data.target
print("Dataset: Iris ({} samples, {} features).".format(X.shape[0], X.shape[1]))
print("Features:", list(X.columns))
print("Target classes:", list(data.target_names))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
model = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
print("\nTree settings: criterion='gini', max_depth=4, random_state=42")
print("Train samples: {} | Test samples: {}".format(len(X_train), len(X_test)))
print("Accuracy: {:.4f}".format(accuracy_score(y_test, y_pred)))
print("Confusion matrix:\n", cm)
print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=data.target_names, digits=4))
print("Tree depth: {} | Number of leaves: {}".format(model.get_depth(), model.get_n_leaves()))

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
plot_tree(model, feature_names=data.feature_names, class_names=list(data.target_names),
          filled=True, rounded=True, impurity=True, fontsize=7, ax=axes[0])
axes[0].set_title("Learned Decision Tree")
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", cbar=False,
            xticklabels=data.target_names, yticklabels=data.target_names, ax=axes[1])
axes[1].set_title("Decision Tree Confusion Matrix")
axes[1].set_xlabel("Predicted class")
axes[1].set_ylabel("Actual class")
fig.tight_layout()
plot_path = OUTPUT_DIR / "Experiment_09_Decision_Tree_and_Confusion.png"
fig.savefig(plot_path, dpi=180, bbox_inches="tight")
print(f"\nSaved tree visualization: {plot_path.relative_to(BASE_DIR)}")
print("\nResult: The tree recursively selected feature thresholds that reduced class impurity. A depth limit controls complexity and helps reduce overfitting.")

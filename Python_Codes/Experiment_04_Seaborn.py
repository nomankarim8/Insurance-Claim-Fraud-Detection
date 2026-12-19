"""Experiment 04: Statistical data visualization using Seaborn."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris

BASE_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
OUTPUT_DIR = BASE_DIR / "Output_Screenshots" / "Experiment_04"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")

print("EXPERIMENT 04 - SEABORN STATISTICAL VISUALIZATION")
iris = load_iris(as_frame=True)
df = iris.frame.copy()
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
df = df.drop(columns="target")
print("Dataset: Iris ({} rows, {} measurement columns plus species).".format(len(df), len(iris.feature_names)))
print("Columns:", list(df.columns))
print("\nFirst five rows:\n", df.head().round(2).to_string(index=False))
print("\nPearson correlation matrix:\n", df[iris.feature_names].corr().round(2).to_string())

# Six statistical plots in one figure.
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
sns.scatterplot(data=df, x="petal length (cm)", y="petal width (cm)", hue="species", ax=axes[0, 0])
axes[0, 0].set_title("Scatter Plot")
sns.lineplot(data=df, x="sepal length (cm)", y="petal length (cm)", hue="species", errorbar=None, ax=axes[0, 1])
axes[0, 1].set_title("Line Plot (class-wise trend)")
sns.barplot(data=df, x="species", y="petal length (cm)", errorbar="sd", color="#4C72B0", ax=axes[0, 2])
axes[0, 2].set_title("Bar Plot (mean ± SD)")
sns.histplot(data=df, x="sepal length (cm)", hue="species", kde=True, element="step", ax=axes[1, 0])
axes[1, 0].set_title("Histogram with KDE")
sns.boxplot(data=df, x="species", y="petal width (cm)", ax=axes[1, 1])
axes[1, 1].set_title("Box Plot")
corr = df[iris.feature_names].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f", ax=axes[1, 2])
axes[1, 2].set_title("Correlation Heatmap")
fig.suptitle("Seaborn: Statistical Plots Using the Iris Dataset", fontsize=16, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.96])
plot_path = OUTPUT_DIR / "Experiment_04_Seaborn_Overview.png"
fig.savefig(plot_path, dpi=180, bbox_inches="tight")

# Pair plot displays pairwise relationships among all four measurements.
pair = sns.pairplot(df, vars=iris.feature_names, hue="species", diag_kind="hist", corner=True)
pair.fig.suptitle("Iris Pair Plot: Pairwise Feature Relationships", y=1.02, fontsize=15)
pair_path = OUTPUT_DIR / "Experiment_04_Seaborn_Pairplot.png"
pair.savefig(pair_path, dpi=180, bbox_inches="tight")
print(f"\nSaved visualization: {plot_path.relative_to(BASE_DIR)}")
print(f"Saved pair plot: {pair_path.relative_to(BASE_DIR)}")
print("\nResult: Seaborn generated scatter, line, bar, histogram, box, heatmap and pairwise plots. The visualizations reveal class separation and feature correlations in the Iris dataset.")

"""Experiment 12: K-Means clustering with elbow and silhouette analysis on Iris."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
OUTPUT_DIR = BASE_DIR / "Output_Screenshots" / "Experiment_12"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("EXPERIMENT 12 - K-MEANS CLUSTERING")
data = load_iris(as_frame=True)
# Use two petal features for a readable cluster plot. Species labels are not used during fitting.
X = data.data[["petal length (cm)", "petal width (cm)"]]
y_reference = data.target
print("Dataset: Iris ({} samples). Clustering features: {}.".format(len(X), list(X.columns)))
print("No class labels are supplied to K-Means during training.")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow method and silhouette analysis for candidate cluster counts.
k_candidates = range(1, 9)
inertias = []
for k in k_candidates:
    candidate = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    candidate.fit(X_scaled)
    inertias.append(candidate.inertia_)
silhouette_by_k = {}
for k in range(2, 7):
    candidate = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    labels = candidate.fit_predict(X_scaled)
    silhouette_by_k[k] = silhouette_score(X_scaled, labels)
print("\nWithin-cluster sum of squares (inertia):")
for k, inertia in zip(k_candidates, inertias):
    print("k={}: {:.4f}".format(k, inertia))
print("\nSilhouette scores:")
for k, score in silhouette_by_k.items():
    print("k={}: {:.4f}".format(k, score))

# Three clusters are selected for this demonstration based on the elbow shape and the dataset's known three groups.
selected_k = 3
model = KMeans(n_clusters=selected_k, init="k-means++", n_init=10, random_state=42)
cluster_labels = model.fit_predict(X_scaled)
centers = model.cluster_centers_
silhouette = silhouette_score(X_scaled, cluster_labels)
ari = adjusted_rand_score(y_reference, cluster_labels)  # post-hoc comparison only; labels were not used for fitting
print("\nSelected k = {}".format(selected_k))
print("Final inertia: {:.4f}".format(model.inertia_))
print("Final silhouette score: {:.4f}".format(silhouette))
print("Adjusted Rand Index vs known species (post-hoc only): {:.4f}".format(ari))
print("Cluster sizes:", dict(zip(*np.unique(cluster_labels, return_counts=True))))
centers_original = scaler.inverse_transform(centers)
print("Centroids in original feature units:\n", pd.DataFrame(centers_original, columns=X.columns).round(2).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
axes[0].plot(list(k_candidates), inertias, marker="o")
axes[0].axvline(selected_k, linestyle="--", color="gray", label=f"Selected k={selected_k}")
axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of clusters (k)")
axes[0].set_ylabel("Inertia (within-cluster sum of squares)")
axes[0].set_xticks(list(k_candidates))
axes[0].legend()
axes[0].grid(True, alpha=0.25)

scatter = axes[1].scatter(X_scaled[:, 0], X_scaled[:, 1], c=cluster_labels, cmap="viridis", s=38, alpha=0.8)
axes[1].scatter(centers[:, 0], centers[:, 1], marker="X", s=230, c="red", edgecolor="black", label="Centroids")
axes[1].set_title("K-Means Clusters (Scaled Petal Features)")
axes[1].set_xlabel("Standardized petal length")
axes[1].set_ylabel("Standardized petal width")
axes[1].legend()
fig.tight_layout()
plot_path = OUTPUT_DIR / "Experiment_12_KMeans_Elbow_and_Clusters.png"
fig.savefig(plot_path, dpi=180, bbox_inches="tight")
print(f"\nSaved visualization: {plot_path.relative_to(BASE_DIR)}")
print("\nResult: K-Means partitioned scaled feature vectors into three groups. The elbow and silhouette analyses support cluster-count selection; the post-hoc ARI compares clusters with known labels but does not affect fitting.")

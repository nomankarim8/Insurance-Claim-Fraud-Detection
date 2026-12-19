"""Experiment 03: Core plotting functions in Matplotlib."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
OUTPUT_DIR = BASE_DIR / "Output_Screenshots" / "Experiment_03"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("EXPERIMENT 03 - MATPLOTLIB VISUALIZATION FUNCTIONS")
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
sales = [12, 15, 14, 18, 22, 25]
products = ["Laptop", "Tablet", "Phone", "Watch"]
quantities = [18, 25, 40, 12]
study_hours = np.array([1, 2, 3, 4, 5, 6, 7, 8])
exam_scores = np.array([42, 48, 55, 61, 68, 74, 81, 88])
exam_scores_grouped = [42, 48, 55, 61, 68, 74, 81, 88, 76, 69, 58, 91, 84, 73, 63]
source_distribution = [45, 30, 15, 10]
source_labels = ["Website", "Referral", "Social media", "Other"]

print("Data prepared: 6 monthly sales values, 4 product categories, 8 study-score pairs, 15 exam scores and 4 traffic sources.")
print("Monthly sales:", dict(zip(months, sales)))
print("Product quantities:", dict(zip(products, quantities)))

# A 3x2 layout demonstrates six common plot types with titles, labels, legends and grid.
fig, axes = plt.subplots(3, 2, figsize=(12, 12))

axes[0, 0].plot(months, sales, marker="o", linewidth=2, label="Sales")
axes[0, 0].set_title("Line Plot: Monthly Sales")
axes[0, 0].set_xlabel("Month")
axes[0, 0].set_ylabel("Sales (units)")
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].bar(products, quantities, label="Quantity")
axes[0, 1].set_title("Bar Chart: Product Quantity")
axes[0, 1].set_xlabel("Product")
axes[0, 1].set_ylabel("Quantity")
axes[0, 1].legend()
axes[0, 1].grid(axis="y", alpha=0.3)

axes[1, 0].scatter(study_hours, exam_scores, color="#C0504D", label="Students")
axes[1, 0].set_title("Scatter Plot: Study Hours vs Score")
axes[1, 0].set_xlabel("Study hours")
axes[1, 0].set_ylabel("Exam score")
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

axes[1, 1].hist(exam_scores_grouped, bins=6, edgecolor="black", alpha=0.8)
axes[1, 1].set_title("Histogram: Exam Score Distribution")
axes[1, 1].set_xlabel("Exam score")
axes[1, 1].set_ylabel("Frequency")

axes[2, 0].pie(source_distribution, labels=source_labels, autopct="%1.1f%%", startangle=90)
axes[2, 0].set_title("Pie Chart: Website Traffic Sources")

axes[2, 1].plot(months, sales, marker="s", color="#548235")
axes[2, 1].set_title("Customized Subplot")
axes[2, 1].set_xlabel("Month")
axes[2, 1].set_ylabel("Sales")
axes[2, 1].grid(True, linestyle="--", alpha=0.4)

fig.suptitle("Matplotlib: Common Data Visualization Functions", fontsize=16, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.97])
plot_path = OUTPUT_DIR / "Experiment_03_Matplotlib_Charts.png"
fig.savefig(plot_path, dpi=180, bbox_inches="tight")
print(f"\nSaved visualization: {plot_path.relative_to(BASE_DIR)}")
print("\nResult: Matplotlib generated line, bar, scatter, histogram, pie and subplot visualizations with readable labels and grid customization.")

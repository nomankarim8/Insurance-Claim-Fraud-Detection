"""Experiment 01: Demonstration of common Pandas operations."""
from io import StringIO
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
OUTPUT_DIR = BASE_DIR / "Output_Screenshots" / "Experiment_01"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("EXPERIMENT 01 - PANDAS LIBRARY OPERATIONS")

# 1. Series and DataFrame creation
marks = pd.Series([82, 76, 91], index=["Asha", "Rafi", "Mina"], name="Marks")
print("\n1) Pandas Series:\n", marks.to_string())

# 2. Read a small CSV dataset (self-contained; no internet required)
csv_data = """Employee,Department,Age,Salary,Experience
Asha,IT,24,62000,2
Rafi,HR,29,54000,5
Mina,IT,27,72000,4
Tuhin,Sales,31,,7
Nila,HR,,58000,3
Sajid,Sales,26,61000,3
"""
df = pd.read_csv(StringIO(csv_data))
print("\n2) DataFrame loaded from CSV:")
print(df.to_string(index=False))
print(f"\nShape: {df.shape} | Columns: {list(df.columns)}")
print("\nFirst three rows:\n", df.head(3).to_string(index=False))
print("\nLast two rows:\n", df.tail(2).to_string(index=False))

# 3. Selecting columns/rows and filtering
print("\n3) Employee and Salary columns:\n", df[["Employee", "Salary"]].to_string(index=False))
print("\nEmployees with salary >= 60000 (before cleaning):\n", df[df["Salary"] >= 60000][["Employee", "Salary"]].to_string(index=False))

# 4. Missing-value handling
print("\n4) Missing values before cleaning:\n", df.isna().sum().to_string())
clean_df = df.copy()
clean_df["Age"] = clean_df["Age"].fillna(clean_df["Age"].median())
clean_df["Salary"] = clean_df["Salary"].fillna(clean_df["Salary"].median())
print("Missing values after median imputation:", int(clean_df.isna().sum().sum()))

# 5. Adding and deleting a column
clean_df["Annual_Bonus"] = clean_df["Salary"] * 0.10
clean_df["Temporary_Flag"] = True
clean_df = clean_df.drop(columns=["Temporary_Flag"])
print("\n5) DataFrame after adding Annual_Bonus and deleting Temporary_Flag:\n", clean_df.to_string(index=False))

# 6. Sorting and grouping
sorted_df = clean_df.sort_values("Salary", ascending=False)
print("\n6) Sorted by Salary (descending):\n", sorted_df[["Employee", "Salary"]].to_string(index=False))
summary = clean_df.groupby("Department").agg(
    Employee_Count=("Employee", "count"),
    Average_Salary=("Salary", "mean"),
    Average_Experience=("Experience", "mean"),
).round(2)
print("\nDepartment-wise summary:\n", summary.to_string())

# 7. Statistical operations
print("\n7) Descriptive statistics for numeric columns:\n", clean_df[["Age", "Salary", "Experience"]].describe().round(2).to_string())
print("Salary mean = {:.2f}; median = {:.2f}; standard deviation = {:.2f}".format(
    clean_df["Salary"].mean(), clean_df["Salary"].median(), clean_df["Salary"].std()))

# Visualization: average salary by department
fig, ax = plt.subplots(figsize=(7.2, 4.5))
summary["Average_Salary"].plot(kind="bar", ax=ax, title="Average Salary by Department", color="#2F75B5")
ax.set_xlabel("Department")
ax.set_ylabel("Average salary")
ax.grid(axis="y", alpha=0.25)
plt.xticks(rotation=0)
fig.tight_layout()
plot_path = OUTPUT_DIR / "Experiment_01_Pandas_Department_Salary.png"
fig.savefig(plot_path, dpi=180, bbox_inches="tight")
print(f"\nSaved visualization: {plot_path.relative_to(BASE_DIR)}")
print("\nResult: Pandas successfully performed data loading, selection, cleaning, transformation, grouping and summary statistics.")

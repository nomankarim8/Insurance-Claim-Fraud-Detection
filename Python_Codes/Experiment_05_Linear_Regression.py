"""Experiment 05: Simple Linear Regression on the Scikit-learn Diabetes dataset."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
OUTPUT_DIR = BASE_DIR / "Output_Screenshots" / "Experiment_05"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("EXPERIMENT 05 - LINEAR REGRESSION")
data = load_diabetes(as_frame=True)
X_all = data.data
# One predictor (BMI) is selected to make a simple regression line easy to interpret.
X = X_all[["bmi"]]
y = data.target
print("Dataset: Diabetes progression ({} rows, {} available predictors).".format(X_all.shape[0], X_all.shape[1]))
print("Selected feature: bmi | Target: quantitative disease-progression measure")
print("Missing values in selected data:", int(X.isna().sum().sum() + y.isna().sum()))
print("Feature summary:\n", X.describe().round(3).to_string())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
print("\nTrain samples: {} | Test samples: {}".format(len(X_train), len(X_test)))
print("Intercept: {:.4f}".format(model.intercept_))
print("Coefficient for bmi: {:.4f}".format(model.coef_[0]))
print("\nEvaluation metrics:")
print("MAE : {:.4f}".format(mae))
print("MSE : {:.4f}".format(mse))
print("RMSE: {:.4f}".format(rmse))
print("R2  : {:.4f}".format(r2))
comparison = pd.DataFrame({"Actual": np.asarray(y_test)[:10], "Predicted": y_pred[:10]}).round(2)
print("\nFirst 10 actual vs predicted values:\n", comparison.to_string(index=False))

# Actual observations and the fitted regression line.
fig, ax = plt.subplots(figsize=(7.5, 5.2))
ax.scatter(X_test["bmi"], y_test, alpha=0.75, label="Actual test observations")
x_line = pd.DataFrame({"bmi": np.linspace(X["bmi"].min(), X["bmi"].max(), 200)})
y_line = model.predict(x_line)
ax.plot(x_line, y_line, linewidth=2.5, label="Fitted regression line")
ax.set_title("Simple Linear Regression: BMI vs Diabetes Progression")
ax.set_xlabel("BMI (standardized dataset feature)")
ax.set_ylabel("Disease progression target")
ax.legend()
ax.grid(True, alpha=0.25)
fig.tight_layout()
plot_path = OUTPUT_DIR / "Experiment_05_Linear_Regression_Fit.png"
fig.savefig(plot_path, dpi=180, bbox_inches="tight")

# Predicted versus actual values with a reference diagonal.
fig, ax = plt.subplots(figsize=(6.5, 5.2))
ax.scatter(y_test, y_pred, alpha=0.75)
minimum = min(float(np.min(y_test)), float(np.min(y_pred)))
maximum = max(float(np.max(y_test)), float(np.max(y_pred)))
ax.plot([minimum, maximum], [minimum, maximum], "k--", label="Ideal prediction")
ax.set_title("Actual vs Predicted Values")
ax.set_xlabel("Actual target")
ax.set_ylabel("Predicted target")
ax.legend()
ax.grid(True, alpha=0.25)
fig.tight_layout()
comparison_path = OUTPUT_DIR / "Experiment_05_Actual_vs_Predicted.png"
fig.savefig(comparison_path, dpi=180, bbox_inches="tight")
print(f"\nSaved regression plot: {plot_path.relative_to(BASE_DIR)}")
print(f"Saved prediction comparison: {comparison_path.relative_to(BASE_DIR)}")
print("\nResult: The model estimated a continuous target from BMI. R2 describes explained variance; the one-feature model is intentionally simple and is not intended for clinical prediction.")

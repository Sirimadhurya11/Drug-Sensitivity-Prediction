
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "drug_model.pkl"
DATA_PATH = BASE_DIR / "data" / "training_data.npz"
OUTPUT_DIR = BASE_DIR / "static" / "shap"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\nDrug Sensitivity Prediction - SHAP Explainability")
print("-------------------------------------------------")

# Load trained model
print("Loading trained model...")
model = joblib.load(MODEL_PATH)

# Load dataset
print("Loading dataset...")
dataset = np.load(DATA_PATH, allow_pickle=True)

X = dataset["X"]
feature_names = dataset["feature_names"]

print("Dataset shape:", X.shape)
print("Number of features:", len(feature_names))

# Use a reproducible sample for SHAP analysis
rng = np.random.default_rng(42)

background_size = min(100, len(X))
explanation_size = min(500, len(X))

background_indices = rng.choice(
    len(X),
    size=background_size,
    replace=False
)

explanation_indices = rng.choice(
    len(X),
    size=explanation_size,
    replace=False
)

X_background = X[background_indices]
X_explain = X[explanation_indices]

# Handle the trained preprocessing pipeline
if hasattr(model, "steps"):
    preprocessing = model[:-1]
    final_model = model.steps[-1][1]

    X_background_transformed = preprocessing.transform(
        X_background
    )

    X_explain_transformed = preprocessing.transform(
        X_explain
    )
else:
    final_model = model
    X_background_transformed = X_background
    X_explain_transformed = X_explain

print("Creating SHAP LinearExplainer...")

# Explain the selected Linear Regression model
explainer = shap.LinearExplainer(
    final_model,
    X_background_transformed
)

print("Calculating SHAP values...")

shap_values = explainer(X_explain_transformed)

# Extract SHAP values
values = shap_values.values

if values.ndim == 3:
    values = values[:, :, 0]

# Calculate mean absolute SHAP importance
mean_importance = np.mean(
    np.abs(values),
    axis=0
)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_SHAP": mean_importance
})

importance_df = importance_df.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
)

# Save feature importance
csv_path = OUTPUT_DIR / "feature_importance.csv"

importance_df.to_csv(
    csv_path,
    index=False
)

print("\nTop 20 Important Features:")
print(importance_df.head(20).to_string(index=False))

# Create SHAP summary plot
print("\nCreating SHAP summary plot...")

plt.figure()

shap.summary_plot(
    values,
    X_explain_transformed,
    feature_names=feature_names,
    max_display=20,
    show=False
)

plt.tight_layout()

summary_path = OUTPUT_DIR / "shap_summary.png"

plt.savefig(
    summary_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Create SHAP feature importance bar plot
print("Creating SHAP feature importance plot...")

plt.figure()

shap.summary_plot(
    values,
    X_explain_transformed,
    feature_names=feature_names,
    plot_type="bar",
    max_display=20,
    show=False
)

plt.tight_layout()

bar_path = OUTPUT_DIR / "shap_feature_importance.png"

plt.savefig(
    bar_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nSHAP analysis completed successfully!")

print("\nGenerated files:")
print("1.", csv_path)
print("2.", summary_path)
print("3.", bar_path)

print("\nTop feature importance is based on mean absolute SHAP values.")

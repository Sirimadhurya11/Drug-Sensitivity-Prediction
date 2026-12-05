
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import LinearSVR
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore", category=UserWarning)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "training_data.npz"
MODEL_DIR = BASE_DIR / "model"
TRAINED_MODELS_DIR = MODEL_DIR / "trained_models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
TRAINED_MODELS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("\n======================================")
print(" DRUG SENSITIVITY MODEL COMPARISON")
print("======================================\n")

print("Loading dataset...")

dataset = np.load(DATA_PATH, allow_pickle=True)

X = dataset["X"]
y = dataset["y"]

print("Dataset loaded successfully.")
print("Input features:", X.shape)
print("Response values:", y.shape)


# --------------------------------------------------
# 3. TRAIN-TEST SPLIT
# --------------------------------------------------

print("\nSplitting dataset into training and testing sets...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# --------------------------------------------------
# 4. DEFINE SIX ML MODELS
# --------------------------------------------------

models = {

    "MLP Regressor": Pipeline([
        ("scaler", StandardScaler()),
        ("model", MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.001,
            learning_rate_init=0.001,
            max_iter=150,
            early_stopping=True,
            validation_fraction=0.10,
            n_iter_no_change=10,
            random_state=42,
            verbose=False
        ))
    ]),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=18,
        min_samples_leaf=2,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42
    ),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=18,
        min_samples_leaf=2,
        random_state=42
    ),

    "Support Vector Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearSVR(
            C=1.0,
            epsilon=0.0,
            max_iter=5000,
            dual="auto",
            random_state=42
        ))
    ]),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        subsample=0.8,
        loss="huber",
        random_state=42
    ),

    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

}


# --------------------------------------------------
# 5. TRAIN AND EVALUATE ALL MODELS
# --------------------------------------------------

results = []
trained_models = {}

for model_name, model in models.items():

    print("\n--------------------------------------")
    print("Training:", model_name)
    print("--------------------------------------")

    start_time = time.time()

    try:

        # Train model
        model.fit(X_train, y_train)

        # Predict test responses
        predictions = model.predict(X_test)

        # Calculate evaluation metrics
        mae = mean_absolute_error(y_test, predictions)

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(y_test, predictions)

        training_time = time.time() - start_time

        # Store trained model
        trained_models[model_name] = model

        # Store results
        results.append({
            "Model": model_name,
            "MAE": float(mae),
            "RMSE": float(rmse),
            "R2": float(r2),
            "Training_Time_Seconds": float(training_time),
            "Status": "Success"
        })

        print("MAE:", round(mae, 4))
        print("RMSE:", round(rmse, 4))
        print("R2 Score:", round(r2, 4))
        print("Training time:", round(training_time, 2), "seconds")

        # Save individual trained model
        filename = (
            model_name.lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
        )

        joblib.dump(
            model,
            TRAINED_MODELS_DIR / f"{filename}.pkl"
        )

    except Exception as error:

        print("ERROR while training", model_name)
        print(error)

        results.append({
            "Model": model_name,
            "MAE": None,
            "RMSE": None,
            "R2": None,
            "Training_Time_Seconds": None,
            "Status": f"Failed: {str(error)}"
        })


# --------------------------------------------------
# 6. CREATE COMPARISON TABLE
# --------------------------------------------------

results_df = pd.DataFrame(results)

successful_results = results_df[
    results_df["Status"] == "Success"
].copy()

if successful_results.empty:
    raise RuntimeError(
        "None of the six models trained successfully."
    )

successful_results = successful_results.sort_values(
    by="MAE",
    ascending=True
).reset_index(drop=True)

successful_results.insert(
    0,
    "Rank",
    range(1, len(successful_results) + 1)
)

print("\n======================================")
print(" MODEL PERFORMANCE COMPARISON")
print("======================================\n")

print(successful_results.to_string(index=False))


# --------------------------------------------------
# 7. SELECT BEST MODEL
# --------------------------------------------------

best_model_name = successful_results.iloc[0]["Model"]

best_model = trained_models[best_model_name]

best_metrics = successful_results.iloc[0].to_dict()

print("\n======================================")
print(" BEST MODEL")
print("======================================")

print("Selected model:", best_model_name)
print("MAE:", round(best_metrics["MAE"], 4))
print("RMSE:", round(best_metrics["RMSE"], 4))
print("R2:", round(best_metrics["R2"], 4))


# --------------------------------------------------
# 8. SAVE BEST MODEL FOR FLASK
# --------------------------------------------------

best_model_path = MODEL_DIR / "drug_model.pkl"

joblib.dump(best_model, best_model_path)

# Also save a clearly named copy
joblib.dump(
    best_model,
    MODEL_DIR / "best_drug_model.pkl"
)

print("\nBest model saved successfully.")


# --------------------------------------------------
# 9. SAVE COMPARISON RESULTS
# --------------------------------------------------

comparison_path = MODEL_DIR / "model_comparison.csv"

successful_results.to_csv(
    comparison_path,
    index=False
)

# Save all evaluation results in JSON
metrics_data = {
    "best_model": best_model_name,
    "selection_metric": "MAE",
    "training_samples": int(len(X_train)),
    "testing_samples": int(len(X_test)),
    "total_features": int(X.shape[1]),
    "results": results_df.replace(
        {np.nan: None}
    ).to_dict(orient="records")
}

metrics_path = MODEL_DIR / "metrics.json"

with open(metrics_path, "w", encoding="utf-8") as file:
    json.dump(metrics_data, file, indent=4)


# --------------------------------------------------
# 10. FINAL SUMMARY
# --------------------------------------------------

print("\n======================================")
print(" TRAINING COMPLETED")
print("======================================")

print("\nFiles created:")

print("1.", best_model_path)
print("2.", MODEL_DIR / "best_drug_model.pkl")
print("3.", comparison_path)
print("4.", metrics_path)
print("5.", TRAINED_MODELS_DIR)

print("\nAll successful models were evaluated")
print("using the same training and testing split.")

print("\nBest model selected:", best_model_name)

print("\nYou can now use the Flask application.")

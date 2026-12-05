import os
import sqlite3
import json
import functools
from pathlib import Path
from datetime import datetime

import numpy as np
import joblib
import shap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    flash
)

from auth import auth_bp
from auth.routes import initialize_auth_database


app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

# Set FLASK_SECRET_KEY in the deployment environment.
# The fallback is only for local development.
secret_key = os.environ.get("FLASK_SECRET_KEY")

if not secret_key:
    if os.environ.get("RENDER") == "true":
        raise RuntimeError(
            "FLASK_SECRET_KEY must be configured in the deployment environment."
        )

    secret_key = "local-development-key-change-before-deployment"

app.config["SECRET_KEY"] = secret_key

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = (
    os.environ.get("RENDER") == "true"
)

app.register_blueprint(auth_bp, url_prefix="/auth")


# --------------------------------------------------
# FILE AND DATABASE PATHS
# --------------------------------------------------

MODEL_PATH = BASE_DIR / "model" / "drug_model.pkl"
DATA_PATH = BASE_DIR / "data" / "training_data.npz"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"

# Local development:
#   database/predictions.db
#
# Render persistent disk:
#   Set APP_DATA_DIR=/var/data
#
# Both prediction and authentication databases will use
# this same directory after auth/routes.py is updated.
DATA_DIR = Path(
    os.environ.get(
        "APP_DATA_DIR",
        str(BASE_DIR / "database")
    )
)

DATABASE_PATH = DATA_DIR / "predictions.db"

SHAP_DIR = BASE_DIR / "static" / "shap"
SHAP_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD TRAINED MODEL AND DATASET
# --------------------------------------------------

model = joblib.load(MODEL_PATH)

dataset = np.load(DATA_PATH, allow_pickle=True)

X = dataset["X"]
feature_names = dataset["feature_names"]

drug_ids = dataset["drug_ids"]
cell_ids = dataset["cell_ids"]

drug_features = dataset["drug_feature_matrix"]
cell_features = dataset["cell_feature_matrix"]

drug_lookup = {
    str(drug): index
    for index, drug in enumerate(drug_ids)
}

cell_lookup = {
    str(cell): index
    for index, cell in enumerate(cell_ids)
}


# --------------------------------------------------
# LOGIN REQUIRED DECORATOR
# --------------------------------------------------

def login_required(view_function):

    @functools.wraps(view_function)
    def wrapped_view(*args, **kwargs):

        if "user_id" not in session:
            flash("Please log in to continue.", "error")
            return redirect(url_for("auth.login"))

        return view_function(*args, **kwargs)

    return wrapped_view


# --------------------------------------------------
# DATABASE INITIALIZATION
# --------------------------------------------------

def initialize_database():

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30
    )

    try:
        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                drug_name TEXT NOT NULL,
                cell_line TEXT NOT NULL,
                predicted_response REAL NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        # Add user_id to an existing database without
        # deleting any previously stored predictions.
        cursor.execute("PRAGMA table_info(predictions)")

        columns = [
            column[1]
            for column in cursor.fetchall()
        ]

        if "user_id" not in columns:
            cursor.execute("""
                ALTER TABLE predictions
                ADD COLUMN user_id INTEGER
            """)

        connection.commit()

    finally:
        connection.close()


def get_prediction_history(user_id):

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30
    )

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT id, drug_name, cell_line,
                   predicted_response, created_at
            FROM predictions
            WHERE user_id = ?
            ORDER BY id DESC
        """, (user_id,))

        return cursor.fetchall()

    finally:
        connection.close()


# --------------------------------------------------
# MODEL METRICS
# --------------------------------------------------

def get_model_metrics():

    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        metrics = json.load(file)

    successful_models = [
        result
        for result in metrics["results"]
        if result["Status"] == "Success"
    ]

    successful_models.sort(
        key=lambda result: result["MAE"]
    )

    return metrics, successful_models


# --------------------------------------------------
# LOCAL SHAP EXPLANATION
# --------------------------------------------------

def generate_local_shap(input_vector):

    if hasattr(model, "steps"):

        preprocessing = model[:-1]
        final_model = model.steps[-1][1]

        background_raw = X[
            np.random.default_rng(42).choice(
                len(X),
                size=min(100, len(X)),
                replace=False
            )
        ]

        background = preprocessing.transform(background_raw)
        explained_input = preprocessing.transform(input_vector)

    else:

        final_model = model
        background = X[:min(100, len(X))]
        explained_input = input_vector

    explainer = shap.LinearExplainer(
        final_model,
        background
    )

    explanation = explainer(explained_input)

    shap_values = np.asarray(
        explanation.values
    ).reshape(-1)

    base_value = float(
        np.asarray(explanation.base_values).reshape(-1)[0]
    )

    local_explanation = shap.Explanation(
        values=shap_values,
        base_values=base_value,
        data=explained_input[0],
        feature_names=feature_names
    )

    chart_path = SHAP_DIR / "local_prediction_shap.png"

    plt.figure(figsize=(11, 7))

    shap.plots.waterfall(
        local_explanation,
        max_display=15,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        chart_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    top_indices = np.argsort(
        np.abs(shap_values)
    )[::-1][:10]

    top_features = []

    for index in top_indices:

        top_features.append({
            "name": str(feature_names[index]),
            "value": float(shap_values[index]),
            "direction": (
                "Increases predicted response"
                if shap_values[index] > 0
                else "Decreases predicted response"
            )
        })

    return top_features


# --------------------------------------------------
# HOME
# --------------------------------------------------

@app.route("/")
def home():

    return render_template(
        "index.html",
        drug_count=len(drug_ids),
        cell_count=len(cell_ids)
    )


# --------------------------------------------------
# DRUG PREDICTION
# --------------------------------------------------

@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():

    if request.method == "GET":

        return render_template(
            "predict.html",
            drugs=[str(drug) for drug in drug_ids],
            cells=[str(cell) for cell in cell_ids]
        )

    drug = request.form.get("drug", "")
    cell = request.form.get("cell", "")

    if drug not in drug_lookup or cell not in cell_lookup:
        return "Invalid drug or cell line selection.", 400

    drug_vector = drug_features[drug_lookup[drug]]
    cell_vector = cell_features[cell_lookup[cell]]

    input_vector = np.concatenate([
        drug_vector,
        cell_vector
    ]).reshape(1, -1)

    prediction = float(
        model.predict(input_vector)[0]
    )

    created_at = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    # Generate local SHAP explanation.
    shap_error = None
    top_features = []

    try:

        top_features = generate_local_shap(input_vector)
        shap_image = "shap/local_prediction_shap.png"

    except Exception as error:

        print("SHAP explanation error:", error)

        shap_image = None
        shap_error = str(error)

    # Save prediction under the logged-in user.
    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30
    )

    try:
        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO predictions
            (
                drug_name,
                cell_line,
                predicted_response,
                created_at,
                user_id
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            drug,
            cell,
            prediction,
            created_at,
            session["user_id"]
        ))

        connection.commit()

    finally:
        connection.close()

    return render_template(
        "results.html",
        prediction=prediction,
        drug=drug,
        cell=cell,
        created_at=created_at,
        shap_image=shap_image,
        shap_error=shap_error,
        top_features=top_features
    )


# --------------------------------------------------
# USER PREDICTION HISTORY
# --------------------------------------------------

@app.route("/history")
@login_required
def history():

    predictions = get_prediction_history(
        session["user_id"]
    )

    return render_template(
        "history.html",
        predictions=predictions
    )


# --------------------------------------------------
# ABOUT
# --------------------------------------------------

@app.route("/about")
def about():

    return render_template("about.html")


# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

@app.route("/model-comparison")
def model_comparison():

    metrics, results = get_model_metrics()

    return render_template(
        "model_comparison.html",
        results=results,
        best_model=metrics["best_model"]
    )


# --------------------------------------------------
# GLOBAL EXPLAINABILITY
# --------------------------------------------------

@app.route("/explainability")
def explainability():

    return render_template("explainability.html")


# --------------------------------------------------
# INITIALIZE DATABASES
# --------------------------------------------------

# This runs when the module is imported by Gunicorn as well
# as when the application is started directly with Python.
initialize_database()
initialize_auth_database()


# --------------------------------------------------
# START APPLICATION LOCALLY
# --------------------------------------------------

if __name__ == "__main__":

    print("\nDrugPredict AI application is starting...")
    print("Home: http://127.0.0.1:5000")
    print("Login: http://127.0.0.1:5000/auth/login")
    print("Register: http://127.0.0.1:5000/auth/register")
    print("Dashboard: http://127.0.0.1:5000/auth/dashboard")
    print("Model comparison: http://127.0.0.1:5000/model-comparison")
    print("Global explainability: http://127.0.0.1:5000/explainability\n")

    app.run(debug=True)
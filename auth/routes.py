
import sqlite3
from pathlib import Path

from flask import (
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session,
    current_app,
)

from auth import auth_bp
from auth.security import hash_password, verify_password


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATABASE_FOLDER = PROJECT_ROOT / "database"
AUTH_DATABASE = DATABASE_FOLDER / "auth.db"


def get_auth_db():
    DATABASE_FOLDER.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(AUTH_DATABASE)
    connection.row_factory = sqlite3.Row

    return connection


def initialize_auth_database():
    with get_auth_db() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not name or not email or not password:
            flash("Please fill in all required fields.", "error")
            return render_template("register.html")

        if len(password) < 8:
            flash("Password must contain at least 8 characters.", "error")
            return render_template("register.html")

        if password != confirm_password:
            flash("Passwords do not match.", "error")
            return render_template("register.html")

        try:
            with get_auth_db() as connection:
                connection.execute(
                    """
                    INSERT INTO users (name, email, password_hash)
                    VALUES (?, ?, ?)
                    """,
                    (name, email, hash_password(password)),
                )

            flash("Registration successful. Please log in.", "success")
            return redirect(url_for("auth.login"))

        except sqlite3.IntegrityError:
            flash("An account with this email already exists.", "error")

        except sqlite3.Error:
            current_app.logger.exception("Registration database error.")
            flash("Unable to create your account. Please try again.", "error")

    return render_template("register.html")


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not email or not password:
            flash("Enter your email and password.", "error")
            return render_template("login.html")

        try:
            with get_auth_db() as connection:
                user = connection.execute(
                    "SELECT * FROM users WHERE email = ?",
                    (email,),
                ).fetchone()

            if user and verify_password(user["password_hash"], password):
                session.clear()
                session["user_id"] = user["id"]
                session["user_name"] = user["name"]
                session["user_email"] = user["email"]

                return redirect(url_for("auth.dashboard"))

            flash("Invalid email or password.", "error")

        except sqlite3.Error:
            current_app.logger.exception("Login database error.")
            flash("Unable to log in. Please try again.", "error")

    return render_template("login.html")


@auth_bp.route("/dashboard")
def dashboard():
    if "user_id" not in session:
        flash("Please log in to access your dashboard.", "error")
        return redirect(url_for("auth.login"))

    return render_template(
        "dashboard.html",
        user_name=session.get("user_name"),
        user_email=session.get("user_email"),
    )


@auth_bp.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("auth.login"))


from flask import Blueprint

auth_bp = Blueprint(
    "auth",
    __name__,
    template_folder="../frontend/templates",
    static_folder="../frontend/static",
    static_url_path="/auth-static"
)

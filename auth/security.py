
from werkzeug.security import generate_password_hash, check_password_hash


def hash_password(password):
    """Securely hash a user's password."""
    return generate_password_hash(password)


def verify_password(stored_hash, password):
    """Check a password against its stored hash."""
    return check_password_hash(stored_hash, password)

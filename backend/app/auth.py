"""Password hashing (bcrypt) and signed bearer tokens (HS256 JWT via PyJWT)."""
from __future__ import annotations
import re, time
import bcrypt, jwt
from app.config import JWT_SECRET, MIN_PASSWORD_LENGTH, TOKEN_TTL_HOURS
from app.schemas import UserRecord
from app import storage

_USERNAME = re.compile(r"^[A-Za-z0-9_.@-]{3,64}$")


def _hash(pw: str) -> str:
    return bcrypt.hashpw(pw.encode(), bcrypt.gensalt()).decode()


def _check(pw: str, h: str) -> bool:
    return bcrypt.checkpw(pw.encode(), h.encode())


def _token(uid: str, name: str) -> str:
    now = int(time.time())
    return jwt.encode({"sub": uid, "name": name, "iat": now, "exp": now + TOKEN_TTL_HOURS * 3600}, JWT_SECRET, algorithm="HS256")


def verify_token(token: str):
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=["HS256"])["sub"]
    except Exception:
        return None


def signup(username: str, password: str, display_name: str = ""):
    username = username.strip()
    if not _USERNAME.match(username):
        raise ValueError("Username must be 3-64 characters: letters, digits, _ . @ -")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters")
    if storage.get_user_by_username(username):
        raise ValueError("Username taken")
    u = UserRecord(username=username, password_hash=_hash(password), display_name=display_name.strip() or username)
    storage.save_user(u)
    return _token(u.user_id, u.username), u


def login(username: str, password: str):
    u = storage.get_user_by_username(username.strip())
    if not u or not _check(password, u.password_hash):
        raise ValueError("Invalid credentials")
    return _token(u.user_id, u.username), u

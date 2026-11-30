"""Runtime configuration, all from environment variables (see .env.example)."""
import os, secrets, shutil
from pathlib import Path
import pytesseract


def _load_dotenv():
    """Minimal .env loader (repo root or backend/); real environment variables always win."""
    root = Path(__file__).resolve().parent.parent.parent
    for f in (root / ".env", root / "backend" / ".env"):
        if f.is_file():
            for line in f.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    if v.strip():
                        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


if "PYTEST_CURRENT_TEST" not in os.environ and not os.environ.get("MMQA_SKIP_DOTENV"):
    _load_dotenv()

ENV = os.environ.get("MMQA_ENV", "development").lower()
BASE_DIR = Path(os.environ.get("MMQA_DATA_DIR", Path(__file__).resolve().parent.parent.parent / "data"))
UPLOADS_DIR = BASE_DIR / "uploads"
DB_PATH = BASE_DIR / "mmqa.sqlite3"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_SIZE_BYTES = int(os.environ.get("MMQA_MAX_UPLOAD_MB", "200")) * 1024 * 1024
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base")
ENABLE_DEMO = os.environ.get("MMQA_ENABLE_DEMO", "false").lower() == "true"
MIN_PASSWORD_LENGTH = int(os.environ.get("MMQA_MIN_PASSWORD_LENGTH", "8"))
TOKEN_TTL_HOURS = int(os.environ.get("MMQA_TOKEN_TTL_HOURS", "24"))
RATE_LIMIT_AUTH = int(os.environ.get("MMQA_RATE_LIMIT_AUTH_PER_MIN", "10"))
RATE_LIMIT_UPLOAD = int(os.environ.get("MMQA_RATE_LIMIT_UPLOAD_PER_MIN", "20"))
MAX_MEDIA_MINUTES = float(os.environ.get("MMQA_MAX_MEDIA_MINUTES", "60"))
INGEST_SYNC = os.environ.get("MMQA_INGEST_SYNC", "false").lower() == "true"
INGEST_WORKERS = int(os.environ.get("MMQA_INGEST_WORKERS", "2"))
MEDIA_TOKEN_MINUTES = int(os.environ.get("MMQA_MEDIA_TOKEN_MINUTES", "30"))
RATE_LIMIT_QUERY = int(os.environ.get("MMQA_RATE_LIMIT_QUERY_PER_MIN", "60"))


def _jwt_secret() -> str:
    s = os.environ.get("JWT_SECRET", "").strip()
    if s:
        if ENV == "production" and len(s) < 32:
            raise RuntimeError("JWT_SECRET must be at least 32 characters in production")
        return s
    if ENV == "production":
        raise RuntimeError("JWT_SECRET is required when MMQA_ENV=production")
    # Development: a random secret kept next to the data, never a value written in the source code.
    f = BASE_DIR / ".jwt_secret"
    if not f.exists():
        f.write_text(secrets.token_hex(32))
    return f.read_text(encoding="utf-8").strip()


JWT_SECRET = _jwt_secret()


def setup_tesseract():
    """Detect and configure the Tesseract OCR executable; returns its path or None."""
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and os.path.exists(env_cmd):
        pytesseract.pytesseract.tesseract_cmd = env_cmd
        return env_cmd
    which_cmd = shutil.which("tesseract")
    if which_cmd:
        pytesseract.pytesseract.tesseract_cmd = which_cmd
        return which_cmd
    for c in (r"C:\Program Files\Tesseract-OCR\tesseract.exe", r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
              os.path.expanduser(r"~\AppData\Local\Tesseract-OCR\tesseract.exe"),
              os.path.expanduser(r"~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe")):
        if os.path.exists(c):
            pytesseract.pytesseract.tesseract_cmd = c
            return c
    return None


TESSERACT_PATH = setup_tesseract()

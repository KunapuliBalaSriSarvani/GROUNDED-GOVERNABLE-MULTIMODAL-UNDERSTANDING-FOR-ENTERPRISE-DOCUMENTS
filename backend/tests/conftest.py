"""Shared test setup: one temporary data directory for the whole session, created before the app is imported."""
import os, sys, tempfile
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
os.environ["MMQA_DATA_DIR"] = tempfile.mkdtemp(prefix="mmqa_test_")
os.environ.setdefault("MMQA_ENV", "test")
os.environ["MMQA_SKIP_DOTENV"] = "1"
os.environ.setdefault("MMQA_INGEST_SYNC", "true")   # uploads finish before the response in tests
os.environ.setdefault("MMQA_SEMANTIC", "off")
os.environ.pop("LLM_API_KEY", None)          # tests never call a remote model
for k in ("AUTH", "UPLOAD", "QUERY"):
    os.environ.setdefault(f"MMQA_RATE_LIMIT_{k}_PER_MIN", "10000")

import pytest  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="session", autouse=True)
def _db():
    from app import storage
    storage.init_db()
    yield


def fixture_path(name: str) -> Path:
    p = FIXTURES / name
    if not p.exists():
        pytest.skip(f"fixture {name} missing")
    return p

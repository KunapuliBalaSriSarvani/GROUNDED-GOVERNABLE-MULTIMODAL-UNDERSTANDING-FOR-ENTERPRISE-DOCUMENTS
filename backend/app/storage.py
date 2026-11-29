"""SQLite storage — all queries user-scoped with strict ownership and transaction safety."""
from __future__ import annotations
import hashlib, json, sqlite3, threading, shutil, logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional
from app.config import DB_PATH, UPLOADS_DIR
from app.schemas import DocumentRecord, EvidenceUnit, UserRecord

logger = logging.getLogger(__name__)
_lock = threading.Lock()

def _c():
    c = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    c.execute("PRAGMA foreign_keys=ON")
    return c

def init_db():
    with _lock, _c() as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript("""
        CREATE TABLE IF NOT EXISTS users(user_id TEXT PRIMARY KEY, data TEXT);
        CREATE TABLE IF NOT EXISTS documents(document_id TEXT PRIMARY KEY, user_id TEXT, data TEXT);
        CREATE INDEX IF NOT EXISTS idx_doc_user ON documents(user_id);
        CREATE TABLE IF NOT EXISTS evidence(evidence_id TEXT PRIMARY KEY, document_id TEXT, data TEXT);
        CREATE INDEX IF NOT EXISTS idx_ev_doc ON evidence(document_id);
        CREATE TABLE IF NOT EXISTS audit_log(id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, query_id TEXT, stage TEXT, payload TEXT, ts TEXT);
        CREATE TABLE IF NOT EXISTS query_history(id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, query_id TEXT, query_text TEXT, status TEXT, confidence REAL, answer_text TEXT, ts TEXT, extra TEXT);
        """)
        # Additive migrations (safe on databases created by earlier releases)
        cols = [r[1] for r in c.execute("PRAGMA table_info(query_history)").fetchall()]
        if "extra" not in cols:
            c.execute("ALTER TABLE query_history ADD COLUMN extra TEXT")
        ucols = [r[1] for r in c.execute("PRAGMA table_info(users)").fetchall()]
        if "username" not in ucols:
            c.execute("ALTER TABLE users ADD COLUMN username TEXT")
            for uid, data in c.execute("SELECT user_id, data FROM users").fetchall():
                c.execute("UPDATE users SET username=? WHERE user_id=?", (json.loads(data)["username"], uid))
        c.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_user_name ON users(username)")
        acols = [r[1] for r in c.execute("PRAGMA table_info(audit_log)").fetchall()]
        if "hash" not in acols:
            c.execute("ALTER TABLE audit_log ADD COLUMN prev_hash TEXT")
            c.execute("ALTER TABLE audit_log ADD COLUMN hash TEXT")
        c.execute("CREATE INDEX IF NOT EXISTS idx_hist_user ON query_history(user_id)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_audit_q ON audit_log(query_id)")

def save_user(u: UserRecord):
    with _lock, _c() as c:
        c.execute("INSERT OR REPLACE INTO users(user_id, data, username) VALUES(?, ?, ?)",
                  (u.user_id, u.model_dump_json(), u.username))

def get_user_by_username(name: str) -> Optional[UserRecord]:
    with _lock, _c() as c:
        r = c.execute("SELECT data FROM users WHERE username=?", (name,)).fetchone()
    return UserRecord.model_validate_json(r[0]) if r else None

def get_user(uid: str) -> Optional[UserRecord]:
    with _lock, _c() as c:
        r = c.execute("SELECT data FROM users WHERE user_id=?", (uid,)).fetchone()
    return UserRecord.model_validate_json(r[0]) if r else None

def save_document(doc: DocumentRecord):
    with _lock, _c() as c:
        c.execute("INSERT OR REPLACE INTO documents VALUES(?, ?, ?)", (doc.document_id, doc.user_id, doc.model_dump_json()))

def get_document(did: str) -> Optional[DocumentRecord]:
    with _lock, _c() as c:
        r = c.execute("SELECT data FROM documents WHERE document_id=?", (did,)).fetchone()
    return DocumentRecord.model_validate_json(r[0]) if r else None

def get_document_by_hash(sha256: str, uid: str) -> Optional[DocumentRecord]:
    """Find existing document with same content hash for the user (duplicate upload prevention)."""
    with _lock, _c() as c:
        rows = c.execute("SELECT data FROM documents WHERE user_id=?", (uid,)).fetchall()
    for r in rows:
        d = DocumentRecord.model_validate_json(r[0])
        if d.sha256 == sha256:
            return d
    return None

def list_documents(uid: str) -> List[DocumentRecord]:
    with _lock, _c() as c:
        rows = c.execute("SELECT data FROM documents WHERE user_id=?", (uid,)).fetchall()
    return [DocumentRecord.model_validate_json(r[0]) for r in rows]

def delete_document(did: str, uid: str) -> bool:
    """Safely delete document: verify ownership, remove DB records in transaction, and clear physical files."""
    doc = get_document(did)
    if not doc or doc.user_id != uid:
        return False

    with _lock, _c() as c:
        c.execute("DELETE FROM evidence WHERE document_id=?", (did,))
        deleted_rows = c.execute("DELETE FROM documents WHERE document_id=? AND user_id=?", (did, uid)).rowcount

    # Clean up physical storage safely
    dest = UPLOADS_DIR / did
    if dest.exists():
        try:
            shutil.rmtree(dest, ignore_errors=True)
        except Exception as e:
            logger.warning("Could not delete physical files for %s: %s", did, e)

    return deleted_rows > 0

def save_evidence(units: List[EvidenceUnit]):
    if not units:
        return
    with _lock, _c() as c:
        c.executemany(
            "INSERT OR REPLACE INTO evidence VALUES(?, ?, ?)",
            [(u.evidence_id, u.document_id, u.model_dump_json()) for u in units]
        )

def load_evidence_for_docs(doc_ids: List[str]) -> List[EvidenceUnit]:
    if not doc_ids:
        return []
    ph = ",".join("?" for _ in doc_ids)
    with _lock, _c() as c:
        rows = c.execute(f"SELECT data FROM evidence WHERE document_id IN ({ph})", doc_ids).fetchall()
    return [EvidenceUnit.model_validate_json(r[0]) for r in rows]

def _audit_hash(prev: str, uid: str, qid: str, stage: str, payload: str, ts: str) -> str:
    return hashlib.sha256("\x1f".join([prev, uid, qid, stage, payload, ts]).encode()).hexdigest()

def audit_write(uid: str, qid: str, stage: str, payload: dict):
    """Append-only, hash-chained audit entry: each row stores the SHA-256 of its content and of the previous row."""
    body = json.dumps(payload, default=str, sort_keys=True)
    ts = datetime.now(timezone.utc).isoformat()
    with _lock, _c() as c:
        r = c.execute("SELECT hash FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
        prev = (r[0] if r and r[0] else "GENESIS")
        h = _audit_hash(prev, uid, qid, stage, body, ts)
        c.execute("INSERT INTO audit_log(user_id, query_id, stage, payload, ts, prev_hash, hash) VALUES(?, ?, ?, ?, ?, ?, ?)",
                  (uid, qid, stage, body, ts, prev, h))

def audit_read(qid: str, uid: str) -> List[dict]:
    with _lock, _c() as c:
        rows = c.execute(
            "SELECT stage, payload, ts, hash FROM audit_log WHERE query_id=? AND user_id=? ORDER BY id",
            (qid, uid)
        ).fetchall()
    return [{"stage": r[0], "payload": json.loads(r[1]), "created_at": r[2], "hash": r[3]} for r in rows]

def audit_verify_chain() -> dict:
    """Recompute every hash; reports the first row whose content or link was altered."""
    with _lock, _c() as c:
        rows = c.execute("SELECT id, user_id, query_id, stage, payload, ts, prev_hash, hash FROM audit_log ORDER BY id").fetchall()
    prev = None
    checked = 0
    for rid, uid, qid, stage, payload, ts, ph, h in rows:
        if h is None:          # rows written before hash-chaining existed
            continue
        if prev is not None and ph != prev:
            return {"intact": False, "broken_at_id": rid, "reason": "link to previous entry altered", "checked": checked}
        if _audit_hash(ph, uid, qid, stage, payload, ts) != h:
            return {"intact": False, "broken_at_id": rid, "reason": "entry content altered", "checked": checked}
        prev = h
        checked += 1
    return {"intact": True, "checked": checked, "head": prev}

def save_query_history(uid: str, qid: str, qt: str, st: str, conf: float, ans: str, extra: dict = None):
    extra_json = json.dumps(extra or {}, default=str)
    with _lock, _c() as c:
        c.execute(
            "INSERT INTO query_history VALUES(NULL, ?, ?, ?, ?, ?, ?, ?, ?)",
            (uid, qid, qt, st, conf, ans, datetime.now(timezone.utc).isoformat(), extra_json)
        )

def get_query_history(uid: str, limit: int = 50) -> List[dict]:
    with _lock, _c() as c:
        rows = c.execute(
            "SELECT query_id, query_text, status, confidence, answer_text, ts, extra FROM query_history WHERE user_id=? ORDER BY id DESC LIMIT ?",
            (uid, limit)
        ).fetchall()

    user_docs = {d.document_id: d.filename for d in list_documents(uid)}
    out = []
    for r in rows:
        extra_data = {}
        if len(r) > 6 and r[6]:
            try:
                extra_data = json.loads(r[6])
            except Exception:
                pass

        # Check document existence for honesty in history references
        scoped_ids = extra_data.get("scoped_document_ids", [])
        sources_info = []
        for did in scoped_ids:
            if did in user_docs:
                sources_info.append({"document_id": did, "filename": user_docs[did], "status": "active"})
            else:
                sources_info.append({"document_id": did, "filename": extra_data.get("filenames", {}).get(did, "Unknown Document"), "status": "deleted"})

        out.append({
            "provider": extra_data.get("provider"),
            "intent": extra_data.get("intent"),
            "query_id": r[0],
            "query": r[1],
            "status": r[2],
            "confidence": r[3],
            "answer": r[4],
            "timestamp": r[5],
            "sources": sources_info,
            "citations_count": extra_data.get("citations_count", 0)
        })
    return out


def purge_history_for_document(uid: str, did: str) -> int:
    """Remove a user's saved answers that drew on a deleted document (the hash-chained audit log is kept)."""
    with _lock, _c() as c:
        rows = c.execute("SELECT id, extra FROM query_history WHERE user_id=?", (uid,)).fetchall()
        ids = [rid for rid, extra in rows if extra and did in (json.loads(extra).get("scoped_document_ids") or [])]
        c.executemany("DELETE FROM query_history WHERE id=?", [(i,) for i in ids])
    return len(ids)

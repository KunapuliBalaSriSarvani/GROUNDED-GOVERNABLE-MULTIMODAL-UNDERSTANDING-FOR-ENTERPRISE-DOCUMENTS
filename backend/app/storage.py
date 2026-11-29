"""SQLite storage: users, workspaces, documents, evidence, embeddings, history and a hash-chained audit log."""
from __future__ import annotations
import hashlib, json, sqlite3, threading, shutil, logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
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
        c.executescript("""
        CREATE TABLE IF NOT EXISTS workspaces(workspace_id TEXT PRIMARY KEY, name TEXT, owner_id TEXT, created_at TEXT);
        CREATE TABLE IF NOT EXISTS memberships(workspace_id TEXT, user_id TEXT, role TEXT, added_at TEXT,
                                               PRIMARY KEY(workspace_id, user_id));
        CREATE INDEX IF NOT EXISTS idx_member_user ON memberships(user_id);
        CREATE TABLE IF NOT EXISTS embeddings(evidence_id TEXT PRIMARY KEY, document_id TEXT, model TEXT, vec BLOB);
        CREATE INDEX IF NOT EXISTS idx_emb_doc ON embeddings(document_id);
        """)
        dcols = [r[1] for r in c.execute("PRAGMA table_info(documents)").fetchall()]
        if "workspace_id" not in dcols:
            c.execute("ALTER TABLE documents ADD COLUMN workspace_id TEXT")
            c.execute("UPDATE documents SET workspace_id = 'ws_' || user_id WHERE workspace_id IS NULL")
        c.execute("CREATE INDEX IF NOT EXISTS idx_doc_ws ON documents(workspace_id)")
        if "workspace_id" not in [r[1] for r in c.execute("PRAGMA table_info(audit_log)").fetchall()]:
            c.execute("ALTER TABLE audit_log ADD COLUMN workspace_id TEXT")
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
    doc.workspace_id = doc.workspace_id or personal_workspace_id(doc.user_id)
    with _lock, _c() as c:
        c.execute("INSERT OR REPLACE INTO documents(document_id, user_id, data, workspace_id) VALUES(?, ?, ?, ?)",
                  (doc.document_id, doc.user_id, doc.model_dump_json(), doc.workspace_id))

def get_document(did: str) -> Optional[DocumentRecord]:
    with _lock, _c() as c:
        r = c.execute("SELECT data FROM documents WHERE document_id=?", (did,)).fetchone()
    return DocumentRecord.model_validate_json(r[0]) if r else None

def get_document_by_hash(sha256: str, uid: str, workspace_id: Optional[str] = None) -> Optional[DocumentRecord]:
    """Same content already in this workspace (duplicate upload prevention)."""
    ws = workspace_id or personal_workspace_id(uid)
    with _lock, _c() as c:
        rows = c.execute("SELECT data FROM documents WHERE workspace_id=?", (ws,)).fetchall()
    for r in rows:
        d = DocumentRecord.model_validate_json(r[0])
        if d.sha256 == sha256:
            return d
    return None

def list_documents(uid: str) -> List[DocumentRecord]:
    with _lock, _c() as c:
        rows = c.execute("SELECT data FROM documents WHERE user_id=?", (uid,)).fetchall()
    return [DocumentRecord.model_validate_json(r[0]) for r in rows]

def delete_document(did: str, uid: str, authorised: bool = False) -> bool:
    """Delete file, evidence, embeddings and record. Uploader only, unless the caller already checked a workspace role."""
    doc = get_document(did)
    if not doc or (doc.user_id != uid and not authorised):
        return False

    with _lock, _c() as c:
        c.execute("DELETE FROM evidence WHERE document_id=?", (did,))
        c.execute("DELETE FROM embeddings WHERE document_id=?", (did,))
        deleted_rows = c.execute("DELETE FROM documents WHERE document_id=?", (did,)).rowcount
    _evidence_changed(did)

    # Clean up physical storage safely
    dest = UPLOADS_DIR / did
    if dest.exists():
        try:
            shutil.rmtree(dest, ignore_errors=True)
        except Exception as e:
            logger.warning("Could not delete physical files for %s: %s", did, e)

    return deleted_rows > 0

_evidence_listeners = []


def on_evidence_change(fn):
    """Register fn(document_id) to be called after a document's evidence is written or removed (index cache)."""
    _evidence_listeners.append(fn)


def _evidence_changed(did: str):
    for fn in _evidence_listeners:
        try:
            fn(did)
        except Exception:
            logger.exception("evidence listener failed")


def save_evidence(units: List[EvidenceUnit]):
    if not units:
        return
    with _lock, _c() as c:
        c.executemany(
            "INSERT OR REPLACE INTO evidence VALUES(?, ?, ?)",
            [(u.evidence_id, u.document_id, u.model_dump_json()) for u in units]
        )
    for did in {u.document_id for u in units}:
        _evidence_changed(did)


def evidence_order(doc_ids: List[str]) -> dict:
    """Position of each document's first evidence row, so cached indexes keep the storage order."""
    if not doc_ids:
        return {}
    ph = ",".join("?" for _ in doc_ids)
    with _lock, _c() as c:
        rows = c.execute(f"SELECT document_id, MIN(rowid) FROM evidence WHERE document_id IN ({ph}) "
                         "GROUP BY document_id", doc_ids).fetchall()
    return {r[0]: r[1] for r in rows}

def load_evidence_for_docs(doc_ids: List[str]) -> List[EvidenceUnit]:
    if not doc_ids:
        return []
    ph = ",".join("?" for _ in doc_ids)
    with _lock, _c() as c:
        rows = c.execute(f"SELECT data FROM evidence WHERE document_id IN ({ph})", doc_ids).fetchall()
    return [EvidenceUnit.model_validate_json(r[0]) for r in rows]

def _audit_hash(prev: str, uid: str, qid: str, stage: str, payload: str, ts: str) -> str:
    return hashlib.sha256("\x1f".join([prev, uid, qid, stage, payload, ts]).encode()).hexdigest()

def audit_write(uid: str, qid: str, stage: str, payload: dict, workspace_id: Optional[str] = None):
    """Append-only, hash-chained audit entry: each row stores the SHA-256 of its content and of the previous row."""
    body = json.dumps(payload, default=str, sort_keys=True)
    ts = datetime.now(timezone.utc).isoformat()
    with _lock, _c() as c:
        r = c.execute("SELECT hash FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
        prev = (r[0] if r and r[0] else "GENESIS")
        h = _audit_hash(prev, uid, qid, stage, body, ts)
        c.execute("INSERT INTO audit_log(user_id, query_id, stage, payload, ts, prev_hash, hash, workspace_id) "
                  "VALUES(?, ?, ?, ?, ?, ?, ?, ?)", (uid, qid, stage, body, ts, prev, h, workspace_id))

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

    extras = []
    for r in rows:
        try:
            extras.append(json.loads(r[6]) if len(r) > 6 and r[6] else {})
        except Exception:
            extras.append({})
    ids = sorted({c["document_id"] for e in extras for c in e.get("cited", [])})
    alive = set()
    if ids:
        ph = ",".join("?" for _ in ids)
        with _lock, _c() as c:
            alive = {x[0] for x in c.execute(f"SELECT document_id FROM documents WHERE document_id IN ({ph})", ids)}
    out = []
    for r, e in zip(rows, extras):
        # Sources = the documents the answer actually quotes (not every document that was searched).
        by_doc: Dict[str, dict] = {}
        for c in e.get("cited", []):
            d = by_doc.setdefault(c["document_id"], {"document_id": c["document_id"], "filename": c["filename"],
                                                    "status": "active" if c["document_id"] in alive else "deleted",
                                                    "locations": []})
            if c.get("location") and c["location"] not in d["locations"]:
                d["locations"].append(c["location"])
        out.append({
            "provider": e.get("provider"), "intent": e.get("intent"),
            "query_id": r[0], "query": r[1], "status": r[2], "confidence": r[3], "answer": r[4], "timestamp": r[5],
            "sources": list(by_doc.values()),
            "searched_count": len(e.get("scoped_document_ids", [])),
            "citations_count": e.get("citations_count", 0),
            "parts": e.get("parts", []),
        })
    return out


def purge_history_for_document(uid: str, did: str) -> int:
    """Remove a user's saved answers that drew on a deleted document (the hash-chained audit log is kept)."""
    with _lock, _c() as c:
        rows = c.execute("SELECT id, extra FROM query_history WHERE user_id=?", (uid,)).fetchall()
        def used(extra):
            e = json.loads(extra)
            if "cited" in e:   # v6.1+: only answers that quote the document
                return did in {c["document_id"] for c in e["cited"]}
            return did in (e.get("scoped_document_ids") or [])
        ids = [rid for rid, extra in rows if extra and used(extra)]
        c.executemany("DELETE FROM query_history WHERE id=?", [(i,) for i in ids])
    return len(ids)


# ----------------------------------------------------------------------------- workspaces and roles
ROLES = ("owner", "admin", "editor", "viewer")
WRITE_ROLES = ("owner", "admin", "editor")
MANAGE_ROLES = ("owner", "admin")


def personal_workspace_id(uid: str) -> str:
    return f"ws_{uid}"


def create_workspace(name: str, owner_id: str, workspace_id: Optional[str] = None) -> dict:
    from uuid import uuid4
    wid = workspace_id or f"ws_{uuid4().hex[:12]}"
    now = datetime.now(timezone.utc).isoformat()
    with _lock, _c() as c:
        c.execute("INSERT OR IGNORE INTO workspaces VALUES(?, ?, ?, ?)", (wid, name, owner_id, now))
        c.execute("INSERT OR IGNORE INTO memberships VALUES(?, ?, 'owner', ?)", (wid, owner_id, now))
    return {"workspace_id": wid, "name": name, "role": "owner"}


def ensure_personal_workspace(uid: str, display_name: str = "") -> str:
    wid = personal_workspace_id(uid)
    create_workspace(f"{display_name or 'My'} workspace (private)", uid, wid)
    return wid


def role_in(uid: str, workspace_id: Optional[str]) -> Optional[str]:
    if not workspace_id:
        return None
    if workspace_id == personal_workspace_id(uid):
        return "owner"
    with _lock, _c() as c:
        r = c.execute("SELECT role FROM memberships WHERE workspace_id=? AND user_id=?", (workspace_id, uid)).fetchone()
    return r[0] if r else None


def can_read(uid: str, doc: DocumentRecord) -> bool:
    return role_in(uid, doc.workspace_id or personal_workspace_id(doc.user_id)) is not None


def can_delete(uid: str, doc: DocumentRecord) -> bool:
    role = role_in(uid, doc.workspace_id or personal_workspace_id(doc.user_id))
    return role in MANAGE_ROLES or (role == "editor" and doc.user_id == uid)


def list_workspaces(uid: str) -> List[dict]:
    with _lock, _c() as c:
        rows = c.execute("""SELECT w.workspace_id, w.name, m.role, w.owner_id,
                                   (SELECT COUNT(*) FROM memberships x WHERE x.workspace_id = w.workspace_id),
                                   (SELECT COUNT(*) FROM documents d WHERE d.workspace_id = w.workspace_id)
                            FROM workspaces w JOIN memberships m ON m.workspace_id = w.workspace_id
                            WHERE m.user_id=? ORDER BY w.created_at""", (uid,)).fetchall()
    out = [{"workspace_id": r[0], "name": r[1], "role": r[2], "owner_id": r[3], "members": r[4], "documents": r[5],
            "personal": r[0] == personal_workspace_id(uid)} for r in rows]
    out.sort(key=lambda w: not w["personal"])
    return out


def workspace_members(workspace_id: str) -> List[dict]:
    with _lock, _c() as c:
        rows = c.execute("SELECT m.user_id, m.role, m.added_at, u.username, u.data FROM memberships m "
                         "LEFT JOIN users u ON u.user_id = m.user_id WHERE m.workspace_id=? ORDER BY m.added_at",
                         (workspace_id,)).fetchall()
    return [{"user_id": r[0], "role": r[1], "added_at": r[2], "username": r[3],
             "display_name": json.loads(r[4]).get("display_name") if r[4] else None} for r in rows]


def set_member(workspace_id: str, user_id: str, role: str):
    if role not in ROLES[1:]:
        raise ValueError(f"role must be one of {ROLES[1:]}")
    now = datetime.now(timezone.utc).isoformat()
    with _lock, _c() as c:
        c.execute("INSERT INTO memberships VALUES(?, ?, ?, ?) ON CONFLICT(workspace_id, user_id) "
                  "DO UPDATE SET role=excluded.role", (workspace_id, user_id, role, now))


def remove_member(workspace_id: str, user_id: str) -> bool:
    with _lock, _c() as c:
        return c.execute("DELETE FROM memberships WHERE workspace_id=? AND user_id=? AND role != 'owner'",
                         (workspace_id, user_id)).rowcount > 0


def workspace_documents(workspace_id: str) -> List[DocumentRecord]:
    with _lock, _c() as c:
        rows = c.execute("SELECT data FROM documents WHERE workspace_id=?", (workspace_id,)).fetchall()
    return [DocumentRecord.model_validate_json(r[0]) for r in rows]


def accessible_documents(uid: str) -> List[DocumentRecord]:
    ids = [w["workspace_id"] for w in list_workspaces(uid)] or [personal_workspace_id(uid)]
    ph = ",".join("?" for _ in ids)
    with _lock, _c() as c:
        rows = c.execute(f"SELECT data FROM documents WHERE workspace_id IN ({ph}) OR user_id=?", (*ids, uid)).fetchall()
    seen, out = set(), []
    for r in rows:
        d = DocumentRecord.model_validate_json(r[0])
        if d.document_id not in seen and can_read(uid, d):
            seen.add(d.document_id)
            out.append(d)
    return out


def workspace_activity(workspace_id: str, limit: int = 200) -> List[dict]:
    with _lock, _c() as c:
        rows = c.execute("SELECT a.user_id, u.username, a.query_id, a.stage, a.payload, a.ts, a.hash FROM audit_log a "
                         "LEFT JOIN users u ON u.user_id = a.user_id WHERE a.workspace_id=? ORDER BY a.id DESC LIMIT ?",
                         (workspace_id, limit)).fetchall()
    return [{"user_id": r[0], "username": r[1], "query_id": r[2], "stage": r[3], "payload": json.loads(r[4]),
             "created_at": r[5], "hash": r[6]} for r in rows]


# ----------------------------------------------------------------------------- evidence lookup, processing queue, embeddings
def delete_evidence_for_document(did: str):
    with _lock, _c() as c:
        c.execute("DELETE FROM evidence WHERE document_id=?", (did,))
        c.execute("DELETE FROM embeddings WHERE document_id=?", (did,))
    _evidence_changed(did)


def get_evidence(eid: str) -> Optional[EvidenceUnit]:
    with _lock, _c() as c:
        r = c.execute("SELECT data FROM evidence WHERE evidence_id=?", (eid,)).fetchone()
    return EvidenceUnit.model_validate_json(r[0]) if r else None


def documents_with_status(status: str) -> List[DocumentRecord]:
    with _lock, _c() as c:
        rows = c.execute("SELECT data FROM documents").fetchall()
    return [d for d in (DocumentRecord.model_validate_json(r[0]) for r in rows) if d.status == status]


def save_embeddings(rows: List[tuple]):
    """rows: (evidence_id, document_id, model, float32 bytes)"""
    if rows:
        with _lock, _c() as c:
            c.executemany("INSERT OR REPLACE INTO embeddings VALUES(?, ?, ?, ?)", rows)


def load_embeddings(doc_ids: List[str], model: str) -> dict:
    if not doc_ids:
        return {}
    ph = ",".join("?" for _ in doc_ids)
    with _lock, _c() as c:
        rows = c.execute(f"SELECT evidence_id, vec FROM embeddings WHERE model=? AND document_id IN ({ph})",
                         (model, *doc_ids)).fetchall()
    return {r[0]: r[1] for r in rows}

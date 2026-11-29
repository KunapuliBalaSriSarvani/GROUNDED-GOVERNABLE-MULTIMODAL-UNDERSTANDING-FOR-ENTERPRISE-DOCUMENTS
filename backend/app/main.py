"""FastAPI application: authenticated, user-scoped document Q&A with a verifiable audit trail."""
from __future__ import annotations
import csv, io, json, logging, os, shutil, time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from app import auth, storage
from app.config import (ENABLE_DEMO, ENV, MAX_UPLOAD_SIZE_BYTES, RATE_LIMIT_AUTH, RATE_LIMIT_QUERY,
                        RATE_LIMIT_UPLOAD, TESSERACT_PATH, UPLOADS_DIR, WHISPER_MODEL)
from app.ingestion.detect import UnsupportedFileError
from app.ingestion.pipeline import ingest_file
from app.reasoning.pipeline import QueryPipeline
from app.reasoning.providers import resolve_provider
from app.schemas import AnswerResult, DocumentRecord, QueryRequest

VERSION = "5.0.0"
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s %(message)s")
logger = logging.getLogger("aiml35")
_pipeline: QueryPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    storage.init_db()
    _pipeline = QueryPipeline(resolve_provider())
    logger.info("AIML-35 v%s ready (env=%s, provider=%s)", VERSION, ENV, _pipeline.provider.name)
    yield


app = FastAPI(title="AIML-35 · Grounded Multimodal Document QA",
              description="Grounded, Governable Multimodal Understanding for Enterprise Documents",
              version=VERSION, lifespan=lifespan)

_origins = [o.strip() for o in os.environ.get("MMQA_CORS_ORIGINS", "").split(",") if o.strip()]
if _origins:
    app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_credentials=True,
                       allow_methods=["GET", "POST", "DELETE", "OPTIONS"], allow_headers=["*"])


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    return resp


# --------------------------------------------------------------------------- rate limiting (per client IP, per minute)
_hits: dict[tuple[str, str], deque] = defaultdict(deque)


def _limit(bucket: str, per_min: int):
    def dep(request: Request):
        if per_min <= 0:
            return
        ip = (request.headers.get("x-forwarded-for", "").split(",")[0].strip()
              or (request.client.host if request.client else "unknown"))
        q, now = _hits[(bucket, ip)], time.time()
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= per_min:
            raise HTTPException(429, "Too many requests. Please wait a minute and try again.")
        q.append(now)
    return dep


def uid(authorization: str = Header(default="")) -> str:
    token = authorization.removeprefix("Bearer ").strip()
    if not token:
        raise HTTPException(401, "Authentication required. Please sign in.")
    user_id = auth.verify_token(token)
    if not user_id or not storage.get_user(user_id):
        raise HTTPException(401, "Session expired or invalid token. Please sign in again.")
    return user_id


class AuthRequest(BaseModel):
    username: str
    password: str
    display_name: str = ""


def _session(token, u):
    return {"token": token, "user_id": u.user_id, "username": u.username, "display_name": u.display_name}


@app.post("/api/auth/signup", dependencies=[Depends(_limit("auth", RATE_LIMIT_AUTH))])
async def signup(r: AuthRequest):
    try:
        return _session(*auth.signup(r.username, r.password, r.display_name))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/auth/login", dependencies=[Depends(_limit("auth", RATE_LIMIT_AUTH))])
async def login(r: AuthRequest):
    try:
        return _session(*auth.login(r.username, r.password))
    except ValueError as e:
        raise HTTPException(401, str(e))


@app.post("/api/auth/demo", dependencies=[Depends(_limit("auth", RATE_LIMIT_AUTH))])
async def demo_login():
    """Shared demo workspace; disabled unless MMQA_ENABLE_DEMO=true."""
    if not ENABLE_DEMO:
        raise HTTPException(404, "Demo access is disabled on this server.")
    u = storage.get_user_by_username("demo_workspace")
    if not u:
        _, u = auth.signup("demo_workspace", os.urandom(16).hex(), display_name="Demo workspace")
    return _session(auth._token(u.user_id, u.username), u)


@app.get("/api/auth/me")
async def me(u: str = Depends(uid)):
    user = storage.get_user(u)
    return {"user_id": user.user_id, "username": user.username, "display_name": user.display_name}


@app.get("/api/config")
async def public_config():
    return {"version": VERSION, "demo_enabled": ENABLE_DEMO,
            "max_upload_mb": MAX_UPLOAD_SIZE_BYTES // (1024 * 1024),
            "provider": _pipeline.provider.name if _pipeline else "none"}


@app.post("/api/upload", response_model=DocumentRecord, dependencies=[Depends(_limit("upload", RATE_LIMIT_UPLOAD))])
async def upload(file: UploadFile = File(...), u: str = Depends(uid)):
    if not file.filename:
        raise HTTPException(400, "Missing filename")
    c = await file.read(MAX_UPLOAD_SIZE_BYTES + 1)
    if len(c) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(413, f"File exceeds maximum upload size of {MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB")
    if not c:
        raise HTTPException(400, "Uploaded file is empty (0 bytes)")
    try:
        return ingest_file(file.filename, c, u)
    except UnsupportedFileError as e:
        raise HTTPException(415, str(e))
    except Exception as e:
        logger.exception("Upload processing error")
        raise HTTPException(500, f"Processing failed: {type(e).__name__}")


@app.post("/api/query", response_model=AnswerResult, dependencies=[Depends(_limit("query", RATE_LIMIT_QUERY))])
async def query(req: QueryRequest, u: str = Depends(uid)):
    if not req.query.strip():
        raise HTTPException(400, "Query cannot be empty")
    return _pipeline.answer(req, u)


def _owned(did: str, u: str) -> DocumentRecord:
    d = storage.get_document(did)
    if not d or d.user_id != u:
        raise HTTPException(404, "Document not found or access denied")
    return d


@app.get("/api/documents", response_model=list[DocumentRecord])
async def list_docs(u: str = Depends(uid)):
    return storage.list_documents(u)


@app.get("/api/documents/{did}", response_model=DocumentRecord)
async def get_doc(did: str, u: str = Depends(uid)):
    return _owned(did, u)


@app.get("/api/documents/{did}/evidence")
async def get_doc_evidence(did: str, u: str = Depends(uid)):
    _owned(did, u)
    return storage.load_evidence_for_docs([did])


@app.get("/api/documents/{did}/file")
async def get_doc_file(did: str, u: str = Depends(uid)):
    d = _owned(did, u)
    fp = UPLOADS_DIR / d.document_id / d.filename
    if not fp.exists():
        raise HTTPException(404, "Physical file not found on disk")
    return FileResponse(str(fp), media_type=d.mime_type, filename=d.filename)


@app.delete("/api/documents/{did}")
async def del_doc(did: str, purge_history: bool = False, u: str = Depends(uid)):
    doc = _owned(did, u)
    if not storage.delete_document(did, u):
        raise HTTPException(500, "Failed to delete document records")
    purged = storage.purge_history_for_document(u, did) if purge_history else 0
    storage.audit_write(u, f"doc:{did}", "document_deleted", {"document_id": did, "filename": doc.filename,
                                                             "history_entries_purged": purged})
    return {"deleted": did, "filename": doc.filename, "status": "permanently_deleted", "history_entries_purged": purged}


@app.get("/api/history")
async def history(limit: int = 100, u: str = Depends(uid)):
    return storage.get_query_history(u, max(1, min(limit, 1000)))


@app.get("/api/history/export")
async def export_history(format: str = "csv", u: str = Depends(uid)):
    """Verification record for auditors: every answer with its status, confidence, sources and audit hash."""
    rows = []
    for h in storage.get_query_history(u, 10000):
        trail = storage.audit_read(h["query_id"], u)
        rows.append({**h, "audit_hash": trail[-1]["hash"] if trail else None,
                     "claims": trail[-1]["payload"].get("claims", []) if trail else []})
    if format == "json":
        return Response(json.dumps(rows, indent=2, default=str), media_type="application/json",
                        headers={"Content-Disposition": "attachment; filename=verification_records.json"})
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["timestamp", "query_id", "question", "status", "confidence", "answer", "sources", "citations",
                "provider", "audit_hash"])
    for r in rows:
        w.writerow([r["timestamp"], r["query_id"], r["query"], r["status"], r["confidence"], r["answer"],
                    "; ".join(s["filename"] for s in r["sources"]), r["citations_count"], r.get("provider"),
                    r["audit_hash"]])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=verification_records.csv"})


@app.get("/api/audit/verify")
async def audit_verify(u: str = Depends(uid)):
    return storage.audit_verify_chain()


@app.get("/api/audit/{qid}")
async def audit(qid: str, u: str = Depends(uid)):
    t = storage.audit_read(qid, u)
    if not t:
        raise HTTPException(404, "Audit record not found")
    return t


@app.get("/api/dashboard")
async def dashboard(u: str = Depends(uid)):
    docs = storage.list_documents(u)
    hist = storage.get_query_history(u, 100)
    mods: dict[str, int] = {}
    for d in docs:
        mods[d.modality.value] = mods.get(d.modality.value, 0) + 1
    confs = [h["confidence"] for h in hist if h["confidence"]]
    return {
        "documents": len(docs),
        "documents_ready": sum(1 for d in docs if d.status == "ready"),
        "documents_failed": sum(1 for d in docs if d.status == "failed"),
        "evidence_units": sum(d.evidence_unit_count for d in docs),
        "modalities": mods,
        "queries_total": len(hist),
        "queries_answered": sum(1 for h in hist if h["status"] in ("answered", "answered_low_confidence")),
        "queries_abstained": sum(1 for h in hist if h["status"].startswith("abstained")),
        "avg_confidence": round(sum(confs) / len(confs), 3) if confs else 0,
        "recent_queries": hist[:6],
        "recent_uploads": [{"document_id": d.document_id, "filename": d.filename, "modality": d.modality.value,
                            "status": d.status, "evidence_count": d.evidence_unit_count,
                            "uploaded_at": d.uploaded_at.isoformat()} for d in docs[-5:]],
        "provider": _pipeline.provider.name if _pipeline else "none",
    }


@app.get("/api/health")
async def health():
    return {"status": "healthy", "version": VERSION, "env": ENV,
            "provider": _pipeline.provider.name if _pipeline else "none",
            "ocr_available": bool(TESSERACT_PATH), "ffmpeg_available": bool(shutil.which("ffmpeg")),
            "whisper_model": WHISPER_MODEL}


_FE = os.path.join(os.path.dirname(__file__), "..", "..", "frontend")
if os.path.isfile(os.path.join(_FE, "index.html")):
    from fastapi.staticfiles import StaticFiles

    @app.get("/")
    async def root():
        return FileResponse(os.path.join(_FE, "index.html"))

    app.mount("/static", StaticFiles(directory=_FE), name="static")

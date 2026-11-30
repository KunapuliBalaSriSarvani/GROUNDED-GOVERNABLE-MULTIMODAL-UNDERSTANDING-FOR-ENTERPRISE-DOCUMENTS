"""FastAPI application: team workspaces, multimodal ingestion, grounded Q&A, evidence previews and a verifiable audit trail."""
from __future__ import annotations
import csv, io, json, logging, os, shutil, threading, time
from starlette.concurrency import run_in_threadpool
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel
from app import auth, preview, storage
from app.config import (ENABLE_DEMO, ENV, INGEST_SYNC, MAX_MEDIA_MINUTES, MAX_UPLOAD_SIZE_BYTES, RATE_LIMIT_AUTH,
                        RATE_LIMIT_QUERY, RATE_LIMIT_UPLOAD, TESSERACT_PATH, UPLOADS_DIR, WHISPER_MODEL)
from app.ingestion import pipeline as ingestion
from app.ingestion.detect import UnsupportedFileError
from app.reasoning.pipeline import QueryPipeline
from app.reasoning.providers import resolve_provider
from app.schemas import AnswerResult, DocumentRecord, QueryRequest

VERSION = "6.1.0"
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s %(message)s")
logger = logging.getLogger("aiml35")
_pipeline: QueryPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    storage.init_db()
    _pipeline = QueryPipeline(resolve_provider())
    try:
        from app import semantic
        semantic.install(_pipeline)
    except Exception as e:  # optional layer; the lexical engine is always available
        logger.info("semantic layer not loaded: %s", e)
    ingestion.recover_pending()
    threading.Thread(target=_warm_index, name="index-warmup", daemon=True).start()
    logger.info("AIML-35 v%s ready (env=%s, provider=%s)", VERSION, ENV, _pipeline.provider.name)
    yield


app = FastAPI(title="AIML-35 · Grounded Multimodal Document QA",
              description="Grounded, Governable Multimodal Understanding for Enterprise Documents",
              version=VERSION, lifespan=lifespan)

_origins = [o.strip() for o in os.environ.get("MMQA_CORS_ORIGINS", "").split(",") if o.strip()]
if _origins:
    app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_credentials=True,
                       allow_methods=["GET", "POST", "DELETE", "OPTIONS"], allow_headers=["*"])


def _warm_index():
    """Build the search index of every ready document after start-up, so the first question is not slow."""
    from app.indexing.index_cache import doc_index
    t, n = time.time(), 0
    for d in storage.documents_with_status("ready"):
        try:
            doc_index(d.document_id)
            n += 1
        except Exception as e:
            logger.warning("index warm-up skipped %s: %s", d.document_id, e)
    logger.info("search index ready for %d documents in %.1f s", n, time.time() - t)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    """Last line of defence: log the stack trace, give the client a clean JSON error with a reference id."""
    ref = os.urandom(4).hex()
    logger.exception("Unhandled error ref=%s on %s %s", ref, request.method, request.url.path)
    return JSONResponse({"detail": f"Something went wrong on the server (reference {ref}). Please try again."},
                        status_code=500)


@app.exception_handler(RequestValidationError)
async def bad_request(request: Request, exc: RequestValidationError):
    first = exc.errors()[0] if exc.errors() else {}
    loc = list(first.get("loc", []))
    where = ".".join(str(x) for x in (loc[1:] if loc and loc[0] in ("body", "query", "path", "header", "form") else loc))
    return JSONResponse({"detail": f"Invalid request: {where or 'input'} - {first.get('msg', 'invalid value')}",
                         "errors": [{"loc": e.get("loc"), "msg": e.get("msg")} for e in exc.errors()]},
                        status_code=422)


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
            "max_upload_mb": MAX_UPLOAD_SIZE_BYTES // (1024 * 1024), "max_media_minutes": MAX_MEDIA_MINUTES,
            "provider": _pipeline.provider.name if _pipeline else "none",
            "semantic": getattr(_pipeline, "semantic_status", {}) if _pipeline else {}}


# --------------------------------------------------------------------------- workspaces (team spaces with roles)
class WorkspaceRequest(BaseModel):
    name: str


class MemberRequest(BaseModel):
    username: str
    role: str = "viewer"


def _role(u: str, wid: str, need: tuple = storage.ROLES) -> str:
    r = storage.role_in(u, wid)
    if r is None:
        raise HTTPException(404, "Workspace not found or you are not a member")
    if r not in need:
        raise HTTPException(403, f"Your role '{r}' cannot do this (needs {' or '.join(need)})")
    return r


@app.get("/api/workspaces")
async def workspaces(u: str = Depends(uid)):
    user = storage.get_user(u)
    storage.ensure_personal_workspace(u, user.display_name if user else "")
    return storage.list_workspaces(u)


@app.post("/api/workspaces")
async def create_ws(r: WorkspaceRequest, u: str = Depends(uid)):
    name = r.name.strip()
    if not 2 <= len(name) <= 80:
        raise HTTPException(400, "Workspace name must be 2-80 characters")
    ws = storage.create_workspace(name, u)
    storage.audit_write(u, f"ws:{ws['workspace_id']}", "workspace_created", {"name": name}, ws["workspace_id"])
    return ws


@app.get("/api/workspaces/{wid}/members")
async def ws_members(wid: str, u: str = Depends(uid)):
    _role(u, wid)
    return storage.workspace_members(wid)


@app.post("/api/workspaces/{wid}/members")
async def ws_add_member(wid: str, r: MemberRequest, u: str = Depends(uid)):
    _role(u, wid, storage.MANAGE_ROLES)
    if wid == storage.personal_workspace_id(u):
        raise HTTPException(400, "Your private workspace cannot be shared. Create a team workspace instead.")
    target = storage.get_user_by_username(r.username.strip())
    if not target:
        raise HTTPException(404, f"No user named '{r.username}'. They need to sign up first.")
    if storage.role_in(target.user_id, wid) == "owner":
        raise HTTPException(400, "The owner's role cannot be changed")
    try:
        storage.set_member(wid, target.user_id, r.role)
    except ValueError as e:
        raise HTTPException(400, str(e))
    storage.audit_write(u, f"ws:{wid}", "member_set", {"username": target.username, "role": r.role}, wid)
    return {"workspace_id": wid, "user_id": target.user_id, "username": target.username, "role": r.role}


@app.delete("/api/workspaces/{wid}/members/{member_id}")
async def ws_remove_member(wid: str, member_id: str, u: str = Depends(uid)):
    if member_id != u:
        _role(u, wid, storage.MANAGE_ROLES)
    if not storage.remove_member(wid, member_id):
        raise HTTPException(400, "Member not found (the owner cannot be removed)")
    storage.audit_write(u, f"ws:{wid}", "member_removed", {"user_id": member_id}, wid)
    return {"removed": member_id}


@app.get("/api/workspaces/{wid}/activity")
async def ws_activity(wid: str, limit: int = 200, u: str = Depends(uid)):
    _role(u, wid, storage.MANAGE_ROLES)
    return storage.workspace_activity(wid, max(1, min(limit, 1000)))


@app.post("/api/upload", response_model=DocumentRecord, dependencies=[Depends(_limit("upload", RATE_LIMIT_UPLOAD))])
async def upload(file: UploadFile = File(...), workspace_id: str = Form(default=""), wait: bool = Form(default=False),
                 u: str = Depends(uid)):
    """Store the file and return at once with status 'processing' (poll GET /api/documents/{id}).
    `wait=true` (or MMQA_INGEST_SYNC=true) processes before responding."""
    if not file.filename:
        raise HTTPException(400, "Missing filename")
    wid = workspace_id.strip() or storage.personal_workspace_id(u)
    _role(u, wid, storage.WRITE_ROLES)
    c = await file.read(MAX_UPLOAD_SIZE_BYTES + 1)
    if len(c) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(413, f"File exceeds maximum upload size of {MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB")
    if not c:
        raise HTTPException(400, "Uploaded file is empty (0 bytes)")
    try:
        doc, new = ingestion.register_upload(file.filename, c, u, wid)
    except UnsupportedFileError as e:
        raise HTTPException(415, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    if new:
        storage.audit_write(u, f"doc:{doc.document_id}", "document_uploaded",
                            {"document_id": doc.document_id, "filename": doc.filename, "sha256": doc.sha256,
                             "modality": doc.modality.value, "size_bytes": doc.size_bytes}, wid)
        if wait or INGEST_SYNC:
            doc = await run_in_threadpool(ingestion.process_document, doc.document_id) or doc
        else:
            ingestion.submit(doc.document_id)
    return doc


@app.post("/api/query", response_model=AnswerResult, dependencies=[Depends(_limit("query", RATE_LIMIT_QUERY))])
async def query(req: QueryRequest, u: str = Depends(uid)):
    if not req.query.strip():
        raise HTTPException(400, "Query cannot be empty")
    if req.workspace_id:
        _role(u, req.workspace_id)
    return await run_in_threadpool(_pipeline.answer, req, u)


def _readable(did: str, u: str) -> DocumentRecord:
    d = storage.get_document(did)
    if not d or not storage.can_read(u, d):
        raise HTTPException(404, "Document not found or access denied")
    return d


_owned = _readable   # backwards-compatible name


@app.get("/api/documents", response_model=list[DocumentRecord])
async def list_docs(workspace_id: str = "", u: str = Depends(uid)):
    if workspace_id:
        _role(u, workspace_id)
        return storage.workspace_documents(workspace_id)
    return storage.list_documents(u)


@app.get("/api/documents/{did}", response_model=DocumentRecord)
async def get_doc(did: str, u: str = Depends(uid)):
    return _readable(did, u)


@app.get("/api/documents/{did}/evidence")
async def get_doc_evidence(did: str, u: str = Depends(uid)):
    _readable(did, u)
    return [{**e.model_dump(mode="json"), "location": e.location_str()} for e in storage.load_evidence_for_docs([did])]


@app.get("/api/documents/{did}/media-token")
async def get_media_token(did: str, u: str = Depends(uid)):
    _readable(did, u)
    return {"token": auth.media_token(u, did)}


def _media_user(did: str, t: str, authorization: str) -> str:
    """File/preview URLs accept the normal bearer header or a short-lived ?t= media token for this document."""
    user = auth.verify_media_token(t, did) if t else None
    if not user:
        user = auth.verify_token(authorization.removeprefix("Bearer ").strip()) if authorization else None
    if not user or not storage.get_user(user):
        raise HTTPException(401, "Authentication required")
    return user


@app.get("/api/documents/{did}/file")
async def get_doc_file(did: str, t: str = Query(default=""), authorization: str = Header(default="")):
    d = _readable(did, _media_user(did, t, authorization))
    fp = UPLOADS_DIR / d.document_id / d.filename
    if not fp.exists():
        raise HTTPException(404, "Physical file not found on disk")
    return FileResponse(str(fp), media_type=d.mime_type, filename=d.filename,
                        content_disposition_type="inline", headers={"Cache-Control": "private, max-age=600"})


@app.get("/api/evidence/{eid}/preview")
async def evidence_preview(eid: str, t: str = Query(default=""), authorization: str = Header(default="")):
    ev = storage.get_evidence(eid)
    if not ev:
        raise HTTPException(404, "Evidence not found")
    d = _readable(ev.document_id, _media_user(ev.document_id, t, authorization))
    png = await run_in_threadpool(preview.render, d, ev)
    if png is None:
        raise HTTPException(404, "No visual preview for this evidence (text or audio)")
    return Response(png, media_type="image/png", headers={"Cache-Control": "private, max-age=600"})


@app.get("/api/evidence/{eid}")
async def evidence_detail(eid: str, u: str = Depends(uid)):
    ev = storage.get_evidence(eid)
    if not ev:
        raise HTTPException(404, "Evidence not found")
    d = _readable(ev.document_id, u)
    return {"evidence": ev, "location": ev.location_str(), "document": {"document_id": d.document_id, "filename": d.filename,
                                         "modality": d.modality.value, "mime_type": d.mime_type},
            "has_preview": d.modality.value in ("pdf", "image", "video")}


@app.post("/api/documents/{did}/reprocess")
async def reprocess(did: str, u: str = Depends(uid)):
    d = _readable(did, u)
    if not storage.can_delete(u, d):
        raise HTTPException(403, "Only the uploader or a workspace admin can reprocess this document")
    if d.status == "processing":
        return d
    storage.delete_evidence_for_document(did)
    d.status, d.processing_error, d.evidence_unit_count = "processing", None, 0
    storage.save_document(d)
    if INGEST_SYNC:
        return await run_in_threadpool(ingestion.process_document, did) or d
    ingestion.submit(did)
    return d


@app.delete("/api/documents/{did}")
async def del_doc(did: str, purge_history: bool = False, u: str = Depends(uid)):
    doc = _readable(did, u)
    if not storage.can_delete(u, doc):
        raise HTTPException(403, "Only the uploader or a workspace owner/admin can delete this document")
    if not storage.delete_document(did, u, authorised=True):
        raise HTTPException(500, "Failed to delete document records")
    purged = storage.purge_history_for_document(u, did) if purge_history else 0
    storage.audit_write(u, f"doc:{did}", "document_deleted", {"document_id": did, "filename": doc.filename,
                                                             "history_entries_purged": purged}, doc.workspace_id)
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
                    "; ".join(s["filename"] + (f' ({", ".join(s.get("locations", []))})' if s.get("locations") else "")
                              for s in r["sources"]), r["citations_count"], r.get("provider"),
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
async def dashboard(workspace_id: str = "", u: str = Depends(uid)):
    if workspace_id:
        _role(u, workspace_id)
    docs = storage.workspace_documents(workspace_id) if workspace_id else storage.list_documents(u)
    hist = storage.get_query_history(u, 100)
    mods: dict[str, int] = {}
    for d in docs:
        mods[d.modality.value] = mods.get(d.modality.value, 0) + 1
    confs = [h["confidence"] for h in hist if h["confidence"]]
    return {
        "documents": len(docs),
        "documents_ready": sum(1 for d in docs if d.status == "ready"),
        "documents_failed": sum(1 for d in docs if d.status == "failed"),
        "documents_processing": sum(1 for d in docs if d.status == "processing"),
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
            "whisper_model": WHISPER_MODEL,
            "semantic": getattr(_pipeline, "semantic_status", {}) if _pipeline else {}}


_FE = os.path.join(os.path.dirname(__file__), "..", "..", "frontend")
if os.path.isfile(os.path.join(_FE, "index.html")):
    from fastapi.staticfiles import StaticFiles

    @app.get("/")
    async def root():
        # no-cache: after an upgrade the browser must load the new page, not a stored old copy
        return FileResponse(os.path.join(_FE, "index.html"), headers={"Cache-Control": "no-cache, must-revalidate"})

    app.mount("/static", StaticFiles(directory=_FE), name="static")

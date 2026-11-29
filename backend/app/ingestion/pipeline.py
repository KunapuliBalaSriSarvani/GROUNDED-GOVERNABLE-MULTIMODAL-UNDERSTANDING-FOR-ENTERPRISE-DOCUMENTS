"""Ingestion: validate -> deduplicate -> store file -> extract evidence (in the background) -> index.

`register_upload` stores the file and returns a 'processing' record at once; `process_document` does the
extraction and is run by a small worker pool, so a 40-minute recording never blocks the web request.
Documents left 'processing' by a crash or restart are re-queued on start-up (`recover_pending`).
`ingest_file` keeps the original synchronous behaviour for scripts and tests.
"""
from __future__ import annotations
import hashlib, json, logging, shutil, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, List, Optional
from app.schemas import Modality, DocumentRecord, ProcessingWarning
from app.config import UPLOADS_DIR, MAX_MEDIA_MINUTES, INGEST_WORKERS
from app.ingestion.detect import detect_modality, mime_for, UnsupportedFileError  # noqa: F401  (re-exported)
from app.ingestion.base import ProcessorUnavailableError
from app.ingestion.text_processor import TextProcessor
from app.ingestion.pdf_processor import PDFProcessor
from app.ingestion.image_processor import ImageProcessor
from app.ingestion.audio_processor import AudioProcessor
from app.ingestion.video_processor import VideoProcessor
from app.ingestion.office_processor import SlidesProcessor, SpreadsheetProcessor, WordProcessor
from app import storage

logger = logging.getLogger(__name__)

_PROC = {
    Modality.TEXT: TextProcessor(),
    Modality.PDF: PDFProcessor(),
    Modality.IMAGE: ImageProcessor(),
    Modality.AUDIO: AudioProcessor(),
    Modality.VIDEO: VideoProcessor(),
    Modality.WORD: WordProcessor(),
    Modality.SPREADSHEET: SpreadsheetProcessor(),
    Modality.SLIDES: SlidesProcessor(),
}

# Hooks run after evidence is saved (e.g. dense embeddings, vision descriptions). Failures never fail ingestion.
POST_PROCESSORS: List[Callable] = []

_pool: Optional[ThreadPoolExecutor] = None


def _executor() -> ThreadPoolExecutor:
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(max_workers=max(1, INGEST_WORKERS), thread_name_prefix="ingest")
    return _pool


def media_duration_s(path: str) -> Optional[float]:
    """Duration in seconds via ffprobe; None when ffprobe is missing or the file has no readable duration."""
    exe = shutil.which("ffprobe")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "-v", "error", "-show_entries", "format=duration", "-of", "json", path],
                             capture_output=True, text=True, timeout=30)
        return float(json.loads(out.stdout or "{}").get("format", {}).get("duration"))
    except Exception:
        return None


def register_upload(filename: str, file_bytes: bytes, user_id: str = "default",
                    workspace_id: Optional[str] = None) -> tuple[DocumentRecord, bool]:
    """Validate and store the file. Returns (record, is_new). Raises UnsupportedFileError / ValueError."""
    clean_filename = Path(filename).name
    if not clean_filename or clean_filename in (".", ".."):
        raise ValueError("Invalid filename")
    if not file_bytes:
        raise ValueError("Uploaded file is empty (0 bytes)")
    workspace_id = workspace_id or storage.personal_workspace_id(user_id)

    content_hash = hashlib.sha256(file_bytes).hexdigest()
    existing = storage.get_document_by_hash(content_hash, user_id, workspace_id)
    if existing and existing.status in ("ready", "processing"):
        logger.info("Duplicate upload by %s (matches %s)", user_id, existing.document_id)
        return existing, False

    mod = detect_modality(clean_filename, file_bytes[:16])
    doc = DocumentRecord(filename=clean_filename, modality=mod, mime_type=mime_for(clean_filename),
                         size_bytes=len(file_bytes), sha256=content_hash, user_id=user_id,
                         workspace_id=workspace_id, status="processing")
    dest = UPLOADS_DIR / doc.document_id
    dest.mkdir(parents=True, exist_ok=True)
    (dest / clean_filename).write_bytes(file_bytes)
    storage.save_document(doc)
    return doc, True


def process_document(document_id: str) -> Optional[DocumentRecord]:
    """Extract evidence for a stored document. Never raises: every failure becomes status='failed' with a reason."""
    doc = storage.get_document(document_id)
    if not doc:
        return None
    t0 = time.time()
    path = UPLOADS_DIR / doc.document_id / doc.filename
    try:
        if not path.exists():
            raise FileNotFoundError("stored file is missing")
        proc = _PROC.get(doc.modality)
        if not proc:
            raise ProcessorUnavailableError(f"no processor for modality '{doc.modality.value}'")
        if doc.modality in (Modality.AUDIO, Modality.VIDEO) and MAX_MEDIA_MINUTES > 0:
            dur = media_duration_s(str(path))
            if dur is not None and dur > MAX_MEDIA_MINUTES * 60:
                raise ValueError(f"recording is {dur / 60:.1f} min; this server accepts up to "
                                 f"{MAX_MEDIA_MINUTES:g} min (MMQA_MAX_MEDIA_MINUTES)")
        r = proc.process(str(path), doc.document_id)
        doc.processing_warnings = r.warnings
        if not r.evidence_units:
            doc.status = "failed"
            doc.processing_error = ("No readable content was found. For scans and photos check the image quality; "
                                    "for audio check that speech is audible.")
        else:
            storage.save_evidence(r.evidence_units)
            doc.status = "ready"
            doc.evidence_unit_count = len(r.evidence_units)
            for hook in POST_PROCESSORS:
                try:
                    hook(doc, r.evidence_units)
                except Exception as e:  # optional enrichments must never break ingestion
                    logger.warning("post-processor %s failed: %s", getattr(hook, "__name__", hook), e)
                    doc.processing_warnings.append(_warn("enrichment_skipped", f"{type(e).__name__}"))
    except ProcessorUnavailableError as e:
        doc.status, doc.processing_error = "failed", f"Processor unavailable on this server: {e}"
    except ValueError as e:
        doc.status, doc.processing_error = "failed", str(e)
    except RuntimeError as e:
        # Processors raise RuntimeError with a message written for the user, e.g. "contains no recognizable speech"
        logger.warning("Ingestion of %s stopped: %s", doc.filename, e)
        doc.status, doc.processing_error = "failed", str(e) or "The file could not be processed."
    except Exception as e:
        logger.exception("Ingestion failed for %s", doc.filename)
        doc.status = "failed"
        doc.processing_error = (f"The file could not be read ({type(e).__name__}). It may be corrupt, "
                                f"password-protected or in an unsupported encoding.")
    doc.processing_ms = round((time.time() - t0) * 1000, 1)
    if storage.get_document(document_id) is None:      # deleted while processing
        storage.delete_evidence_for_document(document_id)
        return None
    storage.save_document(doc)
    return doc


def _warn(code: str, msg: str) -> ProcessingWarning:
    return ProcessingWarning(code=code, message=msg, severity="info")


def submit(document_id: str):
    _executor().submit(process_document, document_id)


def recover_pending() -> int:
    """Re-queue documents a previous run left half-processed."""
    pending = storage.documents_with_status("processing")
    for d in pending:
        storage.delete_evidence_for_document(d.document_id)
        submit(d.document_id)
    if pending:
        logger.info("Re-queued %d unfinished document(s)", len(pending))
    return len(pending)


def ingest_file(filename: str, file_bytes: bytes, user_id: str = "default",
                workspace_id: Optional[str] = None) -> DocumentRecord:
    """Synchronous ingestion (scripts, tests, MMQA_INGEST_SYNC=true)."""
    doc, new = register_upload(filename, file_bytes, user_id, workspace_id)
    if not new and doc.status == "ready":
        return doc
    return process_document(doc.document_id) or doc

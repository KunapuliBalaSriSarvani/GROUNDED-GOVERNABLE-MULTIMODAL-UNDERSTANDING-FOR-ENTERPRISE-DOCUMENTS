"""Ingestion pipeline: modality detection, content-hash deduplication, processor dispatch, and evidence persistence."""
from __future__ import annotations
import hashlib, logging
from pathlib import Path
from app.schemas import Modality, DocumentRecord, ProcessingWarning
from app.config import UPLOADS_DIR
from app.ingestion.detect import detect_modality, mime_for, UnsupportedFileError
from app.ingestion.base import ProcessorUnavailableError
from app.ingestion.text_processor import TextProcessor
from app.ingestion.pdf_processor import PDFProcessor
from app.ingestion.image_processor import ImageProcessor
from app.ingestion.audio_processor import AudioProcessor
from app.ingestion.video_processor import VideoProcessor
from app import storage

logger = logging.getLogger(__name__)

_PROC = {
    Modality.TEXT: TextProcessor(),
    Modality.PDF: PDFProcessor(),
    Modality.IMAGE: ImageProcessor(),
    Modality.AUDIO: AudioProcessor(),
    Modality.VIDEO: VideoProcessor()
}

def ingest_file(filename: str, file_bytes: bytes, user_id: str = "default") -> DocumentRecord:
    # 1. Sanitize filename to prevent directory traversal
    clean_filename = Path(filename).name
    if not clean_filename:
        raise ValueError("Invalid filename")

    # 2. Compute SHA256 content hash
    content_hash = hashlib.sha256(file_bytes).hexdigest()

    # 3. Check for duplicate upload by same user
    existing = storage.get_document_by_hash(content_hash, user_id)
    if existing and existing.status == "ready":
        logger.info("Duplicate file uploaded by %s (matches %s): returning existing record", user_id, existing.document_id)
        return existing

    # 4. Modality detection
    mod = detect_modality(clean_filename, file_bytes[:16])

    doc = DocumentRecord(
        filename=clean_filename,
        modality=mod,
        mime_type=mime_for(clean_filename),
        size_bytes=len(file_bytes),
        sha256=content_hash,
        user_id=user_id
    )

    dest = UPLOADS_DIR / doc.document_id
    dest.mkdir(parents=True, exist_ok=True)
    saved_path = dest / clean_filename
    saved_path.write_bytes(file_bytes)
    storage.save_document(doc)

    proc = _PROC.get(mod)
    if not proc:
        doc.status = "failed"
        doc.processing_error = f"No processor available for modality '{mod.value}'"
        storage.save_document(doc)
        return doc

    try:
        r = proc.process(str(saved_path), doc.document_id)
        if not r.evidence_units:
            doc.status = "failed"
            doc.processing_error = "No usable evidence units could be extracted from this document."
            doc.processing_warnings = r.warnings
        else:
            storage.save_evidence(r.evidence_units)
            doc.status = "ready"
            doc.evidence_unit_count = len(r.evidence_units)
            doc.processing_warnings = r.warnings
    except ProcessorUnavailableError as e:
        doc.status = "failed"
        doc.processing_error = f"Processor unavailable: {e}"
    except Exception as e:
        logger.exception("Ingestion failed for %s", clean_filename)
        doc.status = "failed"
        doc.processing_error = f"{type(e).__name__}: {e}"

    storage.save_document(doc)
    return doc

"""Evidence preview: a PNG of exactly where a cited passage came from.

PDF -> the page rendered with the evidence box outlined; image -> the picture with the region outlined;
video -> the frame at the evidence timestamp. Text and audio have no picture (the UI shows text / seeks audio).
"""
from __future__ import annotations
import io, logging
from functools import lru_cache
from pathlib import Path
from typing import Optional
from PIL import Image, ImageDraw
from app.config import UPLOADS_DIR
from app.schemas import DocumentRecord, EvidenceUnit, Modality

logger = logging.getLogger(__name__)
MAX_W = 1400
OUTLINE = (220, 38, 38)


def _box(draw: ImageDraw.ImageDraw, xy, size):
    x0, y0, x1, y1 = xy
    if x1 - x0 >= size[0] * 0.98 and y1 - y0 >= size[1] * 0.98:   # whole-page/whole-image box: nothing to outline
        return
    pad = 4
    for k in range(3):
        draw.rectangle([x0 - pad - k, y0 - pad - k, x1 + pad + k, y1 + pad + k], outline=OUTLINE)


def _png(img: Image.Image) -> bytes:
    if img.width > MAX_W:
        img = img.resize((MAX_W, int(img.height * MAX_W / img.width)))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "PNG", optimize=True)
    return buf.getvalue()


def _pdf(path: Path, ev: EvidenceUnit) -> Optional[bytes]:
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(str(path))
    try:
        idx = max(0, (ev.page_number or 1) - 1)
        if idx >= len(pdf):
            return None
        page = pdf[idx]
        scale = 1.6
        img = page.render(scale=scale).to_pil()
        if ev.bbox and ev.bbox.unit == "pdf_points":
            _box(ImageDraw.Draw(img), [ev.bbox.x0 * scale, ev.bbox.y0 * scale, ev.bbox.x1 * scale, ev.bbox.y1 * scale],
                 img.size)
        return _png(img)
    finally:
        pdf.close()


def _image(path: Path, ev: EvidenceUnit) -> bytes:
    from PIL import ImageOps
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if ev.bbox and ev.bbox.unit == "pixels":
        _box(ImageDraw.Draw(img), [ev.bbox.x0, ev.bbox.y0, ev.bbox.x1, ev.bbox.y1], img.size)
    return _png(img)


def _video(path: Path, ev: EvidenceUnit) -> Optional[bytes]:
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(ev.timestamp_start_ms or 0))
        ok, frame = cap.read()
        if not ok:
            return None
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if ev.bbox and ev.bbox.unit == "pixels":
            _box(ImageDraw.Draw(img), [ev.bbox.x0, ev.bbox.y0, ev.bbox.x1, ev.bbox.y1], img.size)
        return _png(img)
    finally:
        cap.release()


@lru_cache(maxsize=256)
def _cached(path: str, mtime: float, ev_json: str, modality: str) -> Optional[bytes]:
    ev = EvidenceUnit.model_validate_json(ev_json)
    p = Path(path)
    if modality == Modality.PDF.value:
        return _pdf(p, ev)
    if modality == Modality.IMAGE.value:
        return _image(p, ev)
    if modality == Modality.VIDEO.value:
        return _video(p, ev)
    return None


def render(doc: DocumentRecord, ev: EvidenceUnit) -> Optional[bytes]:
    """PNG bytes, or None when this modality has no visual (text, audio) or rendering failed."""
    path = UPLOADS_DIR / doc.document_id / doc.filename
    if not path.exists():
        return None
    try:
        return _cached(str(path), path.stat().st_mtime, ev.model_dump_json(), doc.modality.value)
    except Exception as e:
        logger.warning("preview failed for %s: %s", ev.evidence_id, e)
        return None

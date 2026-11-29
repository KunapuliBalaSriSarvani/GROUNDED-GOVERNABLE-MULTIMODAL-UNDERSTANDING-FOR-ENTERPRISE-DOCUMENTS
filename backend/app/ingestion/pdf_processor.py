"""PDF processor: digital extraction with section-level chunking, table extraction, and scanned OCR fallback."""
from __future__ import annotations
import re, logging
import pdfplumber
from app.schemas import EvidenceUnit, Modality, BoundingBox, ProcessingWarning
from app.ingestion.base import ModalityProcessor, ProcessorResult
from app.config import setup_tesseract

logger = logging.getLogger(__name__)
_SEC_PATTERN = re.compile(r"^(?:[0-9]+[\.\)]\s+|[A-Z][a-zA-Z\s]{2,25}:|Appendix\s+[A-Z0-9]?)")

class PDFProcessor(ModalityProcessor):
    name = "pdf"

    def __init__(self):
        setup_tesseract()

    def process(self, fp: str, doc_id: str) -> ProcessorResult:
        setup_tesseract()
        units: list[EvidenceUnit] = []
        warns: list[ProcessingWarning] = []

        try:
            pdf = pdfplumber.open(fp)
        except Exception as e:
            err_msg = str(e)
            if "password" in err_msg.lower() or "encrypted" in err_msg.lower():
                raise RuntimeError("PDF is password-protected or encrypted.") from e
            raise RuntimeError(f"Failed to open PDF document: {err_msg}") from e

        with pdf:
            if not pdf.pages:
                warns.append(ProcessingWarning(code="pdf_empty", message="PDF has 0 pages", severity="warning"))
                return ProcessorResult(evidence_units=[], warnings=warns)

            for pi, page in enumerate(pdf.pages, 1):
                raw_text = (page.extract_text() or "").strip()

                # If page has very little or no digital text, use OCR
                if len(raw_text) < 20:
                    ou, ow = self._ocr(page, pi, doc_id)
                    units.extend(ou)
                    warns.extend(ow)
                    continue

                # 1. Extract digital tables first so table regions are known
                tables_units, table_bboxes = self._tables(page, pi, doc_id)
                units.extend(tables_units)

                # 2. Extract paragraph & section-level chunks
                block_units = self._blocks(page, pi, doc_id, exclude_bboxes=table_bboxes)
                units.extend(block_units)

        if not units:
            warns.append(ProcessingWarning(code="no_pdf_content", message="No extractable text or tables found in PDF", severity="warning"))

        return ProcessorResult(evidence_units=units, warnings=warns)

    def _blocks(self, page, pi: int, did: str, exclude_bboxes: list[tuple[float, float, float, float]] = None) -> list[EvidenceUnit]:
        """Group extracted words into meaningful paragraph/section chunks rather than entire pages."""
        words = page.extract_words(use_text_flow=False)
        if not words:
            return []

        # Filter out words that fall entirely inside extracted table bboxes
        if exclude_bboxes:
            def inside_any_table(w):
                wx, wy = (w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2
                for tx0, ty0, tx1, ty1 in exclude_bboxes:
                    if tx0 <= wx <= tx1 and ty0 <= wy <= ty1:
                        return True
                return False
            words = [w for w in words if not inside_any_table(w)]

        if not words:
            return []

        # Sort words into lines
        ws = sorted(words, key=lambda w: (round(w["top"], 1), w["x0"]))
        lines = []
        for w in ws:
            if lines and abs(w["top"] - lines[-1][-1]["top"]) <= 3.5:
                lines[-1].append(w)
            else:
                lines.append([w])

        # Group lines into section/paragraph blocks
        raw_blocks: list[list[list[dict]]] = []
        last_bottom = None

        for ln in lines:
            line_text = " ".join(w["text"] for w in ln).strip()
            top = min(w["top"] for w in ln)
            bot = max(w["bottom"] for w in ln)
            h = bot - top
            gap = (top - last_bottom) if last_bottom is not None else 0

            # Detect section header
            is_new_section = bool(_SEC_PATTERN.match(line_text))
            is_large_gap = gap > (h * 1.8) and gap > 6.0

            if raw_blocks and (is_new_section or is_large_gap):
                raw_blocks.append([ln])
            elif raw_blocks:
                raw_blocks[-1].append(ln)
            else:
                raw_blocks.append([ln])

            last_bottom = bot

        # Merge isolated headings with the paragraph immediately following them
        merged_blocks: list[list[list[dict]]] = []
        for bl in raw_blocks:
            bl_text = " ".join(" ".join(w["text"] for w in l) for l in bl).strip()
            # If the previous block was just a short heading (e.g. "7. Contacts")
            if merged_blocks:
                prev_text = " ".join(" ".join(w["text"] for w in l) for l in merged_blocks[-1]).strip()
                if _SEC_PATTERN.match(prev_text) and len(prev_text.split()) <= 4 and len(prev_text) < 30:
                    merged_blocks[-1].extend(bl)
                    continue
            merged_blocks.append(bl)

        out = []
        for bl in merged_blocks:
            bw = [w for l in bl for w in l]
            text = " ".join(" ".join(w["text"] for w in l) for l in bl).strip()
            if not text or len(text) < 4:
                continue

            # Determine section title if present
            first_line = " ".join(w["text"] for w in bl[0]).strip()
            sec_title = first_line.split("\n")[0][:60] if _SEC_PATTERN.match(first_line) else None

            out.append(EvidenceUnit(
                document_id=did,
                modality=Modality.PDF,
                source_type="pdf_text_block",
                text=text,
                page_number=pi,
                section_path=sec_title,
                bbox=BoundingBox(
                    x0=round(min(w["x0"] for w in bw), 1),
                    y0=round(min(w["top"] for w in bw), 1),
                    x1=round(max(w["x1"] for w in bw), 1),
                    y1=round(max(w["bottom"] for w in bw), 1),
                    unit="pdf_points"
                ),
                extraction_method="pdfplumber.sections",
                extraction_confidence=1.0
            ))
        return out

    def _tables(self, page, pi: int, did: str) -> tuple[list[EvidenceUnit], list[tuple[float, float, float, float]]]:
        out = []
        bboxes = []
        try:
            tables = page.find_tables()
        except Exception as e:
            logger.debug("Table detection exception: %s", e)
            return [], []

        for t in tables:
            data = t.extract()
            if not data or len(data) < 2:
                continue
            # Render as clean markdown table
            header = data[0]
            header_str = " | ".join(str(c or "").strip() for c in header)
            sep_str = " | ".join("---" for _ in header)
            rows_str = "\n".join(" | ".join(str(c or "").strip() for c in row) for row in data[1:] if any(row))
            rendered = f"{header_str}\n{sep_str}\n{rows_str}".strip()

            x0, y0, x1, y1 = t.bbox
            bboxes.append((x0, y0, x1, y1))
            out.append(EvidenceUnit(
                document_id=did,
                modality=Modality.PDF,
                source_type="pdf_table",
                text=rendered,
                page_number=pi,
                section_path="Table",
                bbox=BoundingBox(x0=round(x0, 1), y0=round(y0, 1), x1=round(x1, 1), y1=round(y1, 1), unit="pdf_points"),
                extraction_method="pdfplumber.tables",
                extraction_confidence=0.95
            ))
        return out, bboxes

    def _ocr(self, page, pi: int, did: str) -> tuple[list[EvidenceUnit], list[ProcessingWarning]]:
        import pytesseract
        setup_tesseract()
        warns = [ProcessingWarning(code="pdf_ocr_invoked", message=f"Page {pi}: OCR invoked for scanned page", severity="info")]
        try:
            img = page.to_image(resolution=200).original
        except Exception as e:
            warns.append(ProcessingWarning(code="pdf_ocr_render_fail", message=f"Failed to render page image: {e}", severity="error"))
            return [], warns

        try:
            data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
        except Exception as e:
            warns.append(ProcessingWarning(code="tesseract_ocr_fail", message=str(e), severity="error"))
            return [], warns

        sc = 72.0 / 200.0
        units = []
        n = len(data.get("text", []))
        i = 0
        while i < n:
            if not data["text"][i].strip():
                i += 1
                continue
            ln = data["line_num"][i]
            wds, confs, xs0, ys0, xs1, ys1 = [], [], [], [], [], []
            while i < n and data["line_num"][i] == ln:
                txt = data["text"][i].strip()
                if txt:
                    wds.append(txt)
                    try:
                        c = float(data["conf"][i])
                        if c >= 0:
                            confs.append(c)
                    except (ValueError, TypeError):
                        pass
                    x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
                    xs0.append(x)
                    ys0.append(y)
                    xs1.append(x + w)
                    ys1.append(y + h)
                i += 1
            t = " ".join(wds).strip()
            if not t or len(t) < 3:
                continue
            avg = (sum(confs) / len(confs) / 100.0) if confs else 0.5
            units.append(EvidenceUnit(
                document_id=did,
                modality=Modality.PDF,
                source_type="pdf_ocr_block",
                text=t,
                page_number=pi,
                bbox=BoundingBox(
                    x0=round(min(xs0) * sc, 1),
                    y0=round(min(ys0) * sc, 1),
                    x1=round(max(xs1) * sc, 1),
                    y1=round(max(ys1) * sc, 1),
                    unit="pdf_points"
                ),
                extraction_method="tesseract.ocr",
                extraction_confidence=round(avg, 3)
            ))
        return units, warns

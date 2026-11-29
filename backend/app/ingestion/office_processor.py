"""Microsoft Office documents: Word (.docx), Excel (.xlsx) and PowerPoint (.pptx).

Word        -> paragraphs under their heading path, tables as pipe tables, OCR of embedded pictures
Excel       -> each sheet as pipe tables (header row repeated in every 100-row block), with sheet and row range
PowerPoint  -> per slide: title, text boxes, tables, speaker notes, OCR of pictures; location = slide number

Everything is read with pure-Python libraries (python-docx, openpyxl, python-pptx); no Office installation is needed.
Old binary formats (.doc, .xls, .ppt) are refused at upload with a request to save in the modern format.
"""
from __future__ import annotations
import io, os, re, tempfile
from typing import Iterable, List, Optional
from app.schemas import EvidenceUnit, Modality, ProcessingWarning
from app.ingestion.base import ModalityProcessor, ProcessorResult

MAX_PICTURES = 25
ROWS_PER_BLOCK = 100
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def _clean(t: str) -> str:
    return re.sub(r"[ \t ]+", " ", (t or "").replace("\x0b", "\n")).strip()


def _pipe(rows: List[List[str]]) -> str:
    return "\n".join("| " + " | ".join(c.replace("|", "/").replace("\n", " ") for c in r) + " |" for r in rows)


def _chunks(text: str, limit: int = 700) -> Iterable[str]:
    """Long paragraphs are split into sentence groups so a citation points at a readable passage."""
    if len(text) <= limit:
        yield text
        return
    cur = ""
    for s in _SENT.split(text):
        if cur and len(cur) + len(s) > limit:
            yield cur.strip()
            cur = ""
        cur += " " + s
    if cur.strip():
        yield cur.strip()


def _ocr_picture(blob: bytes, doc_id: str, modality: Modality, source: str, **loc) -> List[EvidenceUnit]:
    """OCR text of an embedded picture (screenshots of tables or dashboards are common in reports)."""
    from app.ingestion.image_processor import ImageProcessor
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(blob))
        if min(im.size) < 80:              # icons and bullets
            return []
        fd, path = tempfile.mkstemp(suffix=".png")     # closed before use: Windows cannot reopen an open temp file
        os.close(fd)
        try:
            im.convert("RGB").save(path)
            r = ImageProcessor().process(path, doc_id)
        finally:
            os.remove(path)
    except Exception:
        return []
    out = []
    for u in r.evidence_units:
        if u.source_type in ("image_full_ocr", "image_table", "image_metric_pair") and len(u.text.strip()) > 3:
            out.append(EvidenceUnit(document_id=doc_id, modality=modality, source_type=f"{source}_{u.source_type}",
                                    text=u.text, extraction_method="tesseract (embedded picture)",
                                    extraction_confidence=u.extraction_confidence, **loc))
    return out


class WordProcessor(ModalityProcessor):
    name = "word"

    def process(self, fp: str, doc_id: str) -> ProcessorResult:
        import docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph
        d = docx.Document(fp)
        units: List[EvidenceUnit] = []
        warnings: List[ProcessingWarning] = []
        heads: List[str] = []
        para_no = 0

        def section(extra: str = "") -> Optional[str]:
            s = " > ".join(heads)
            return (f"{s} ({extra})" if s else extra) or None

        for el in d.element.body.iterchildren():
            tag = el.tag.rsplit("}", 1)[-1]
            if tag == "p":
                p = Paragraph(el, d)
                text = _clean(p.text)
                if not text:
                    continue
                style = (p.style.name if p.style is not None else "") or ""
                m = re.match(r"(Heading|Title)\s*(\d*)", style)
                if m:
                    level = int(m.group(2) or 1) if m.group(1) == "Heading" else 1
                    heads = heads[:level - 1] + [text]
                    continue
                para_no += 1
                for chunk in _chunks(text):
                    units.append(EvidenceUnit(document_id=doc_id, modality=Modality.WORD, source_type="docx_paragraph",
                                              text=chunk, section_path=section(f"paragraph {para_no}"),
                                              extraction_method="python-docx", extraction_confidence=1.0))
            elif tag == "tbl":
                t = Table(el, d)
                rows = []
                for r in t.rows:
                    cells, last = [], None
                    for c in r.cells:            # merged cells repeat; keep each once
                        if c._tc is last:
                            continue
                        last = c._tc
                        cells.append(_clean(c.text))
                    if any(cells):
                        rows.append(cells)
                if rows:
                    units.append(EvidenceUnit(document_id=doc_id, modality=Modality.WORD, source_type="docx_table",
                                              text=_pipe(rows), section_path=section("table"),
                                              extraction_method="python-docx.table", extraction_confidence=1.0))
        # headers and footers often carry document ids, owners and versions
        seen = set()
        for s in d.sections:
            for part, label in ((s.header, "header"), (s.footer, "footer")):
                try:
                    t = _clean("\n".join(p.text for p in part.paragraphs))
                except Exception:
                    t = ""
                if t and t not in seen:
                    seen.add(t)
                    units.append(EvidenceUnit(document_id=doc_id, modality=Modality.WORD, source_type=f"docx_{label}",
                                              text=t, section_path=label, extraction_method="python-docx",
                                              extraction_confidence=1.0))
        pics = [r.target_part.blob for r in d.part.rels.values() if "image" in r.reltype]
        for i, blob in enumerate(pics[:MAX_PICTURES], 1):
            units += _ocr_picture(blob, doc_id, Modality.WORD, "docx_picture", section_path=f"picture {i}")
        if len(pics) > MAX_PICTURES:
            warnings.append(ProcessingWarning(code="pictures_skipped", severity="info",
                                              message=f"{len(pics) - MAX_PICTURES} pictures beyond the first {MAX_PICTURES} were not read"))
        return ProcessorResult(evidence_units=units, warnings=warnings)


class SpreadsheetProcessor(ModalityProcessor):
    name = "spreadsheet"

    def process(self, fp: str, doc_id: str) -> ProcessorResult:
        import openpyxl
        wb = openpyxl.load_workbook(fp, read_only=True, data_only=True)
        units: List[EvidenceUnit] = []
        for ws in wb.worksheets:
            rows = []
            for n, r in enumerate(ws.iter_rows(values_only=True), 1):
                cells = ["" if v is None else (f"{v:g}" if isinstance(v, float) else str(v)).strip() for v in r]
                while cells and not cells[-1]:
                    cells.pop()
                if any(cells):
                    rows.append((n, cells))
            if not rows:
                continue
            width = max(len(c) for _, c in rows)
            rows = [(n, c + [""] * (width - len(c))) for n, c in rows]
            (hn, header), body = rows[0], rows[1:]
            if not body:
                body, header = rows, [f"Column {i + 1}" for i in range(width)]
            for i in range(0, len(body), ROWS_PER_BLOCK):
                block = body[i:i + ROWS_PER_BLOCK]
                units.append(EvidenceUnit(
                    document_id=doc_id, modality=Modality.SPREADSHEET, source_type="xlsx_table",
                    text=_pipe([header] + [c for _, c in block]),
                    section_path=f"sheet '{ws.title}', rows {block[0][0]}–{block[-1][0]}",
                    extraction_method="openpyxl (cached values)", extraction_confidence=1.0))
        wb.close()
        return ProcessorResult(evidence_units=units)


class SlidesProcessor(ModalityProcessor):
    name = "slides"

    def process(self, fp: str, doc_id: str) -> ProcessorResult:
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE_TYPE
        prs = Presentation(fp)
        units: List[EvidenceUnit] = []
        pictures = 0

        def walk(shapes):
            for sh in shapes:
                if sh.shape_type == MSO_SHAPE_TYPE.GROUP:
                    yield from walk(sh.shapes)
                else:
                    yield sh

        for no, slide in enumerate(prs.slides, 1):
            title = _clean(slide.shapes.title.text) if slide.shapes.title is not None and slide.shapes.title.has_text_frame else ""
            sec = f"{title}" if title else None
            for sh in walk(slide.shapes):
                if sh.has_text_frame and sh != slide.shapes.title:
                    text = _clean("\n".join(p.text for p in sh.text_frame.paragraphs if p.text.strip()))
                    if text:
                        units.append(EvidenceUnit(document_id=doc_id, modality=Modality.SLIDES, source_type="pptx_text",
                                                  text=(f"{title}: {text}" if title else text), page_number=no,
                                                  section_path=sec, extraction_method="python-pptx",
                                                  extraction_confidence=1.0))
                elif getattr(sh, "has_table", False) and sh.has_table:
                    rows = [[_clean(c.text) for c in r.cells] for r in sh.table.rows]
                    rows = [r for r in rows if any(r)]
                    if rows:
                        units.append(EvidenceUnit(document_id=doc_id, modality=Modality.SLIDES, source_type="pptx_table",
                                                  text=_pipe(rows), page_number=no, section_path=sec,
                                                  extraction_method="python-pptx.table", extraction_confidence=1.0))
                elif sh.shape_type == MSO_SHAPE_TYPE.PICTURE and pictures < MAX_PICTURES:
                    pictures += 1
                    units += _ocr_picture(sh.image.blob, doc_id, Modality.SLIDES, "pptx_picture",
                                          page_number=no, section_path=sec)
            if title:
                units.append(EvidenceUnit(document_id=doc_id, modality=Modality.SLIDES, source_type="pptx_title",
                                          text=title, page_number=no, extraction_method="python-pptx",
                                          extraction_confidence=1.0))
            if slide.has_notes_slide:
                notes = _clean(slide.notes_slide.notes_text_frame.text if slide.notes_slide.notes_text_frame else "")
                if notes:
                    units.append(EvidenceUnit(document_id=doc_id, modality=Modality.SLIDES, source_type="pptx_notes",
                                              text=notes, page_number=no, section_path=(sec or "") + " (speaker notes)",
                                              extraction_method="python-pptx", extraction_confidence=1.0))
        return ProcessorResult(evidence_units=units)

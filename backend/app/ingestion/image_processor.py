"""Image processor: OCR with pixel boxes, key-value and label-over-number pairing, and a layout summary.

Every evidence unit holds only text Tesseract read from this image; nothing is added from templates.
"""
from __future__ import annotations
import os, re, logging
from PIL import Image
import pytesseract
from app.schemas import EvidenceUnit, Modality, BoundingBox, ProcessingWarning
from app.ingestion.base import ModalityProcessor, ProcessorResult
from app.config import setup_tesseract

logger = logging.getLogger(__name__)
_GAP = 35
_LABEL_VALUE = re.compile(r"^[A-Za-z][A-Za-z &/()%.-]{2,40}\s+[-+]?[$₹€£]?\d[\d,.]*\s*%?$")


def _split_at_gaps(words):
    """Split one OCR line into segments where the gap between words exceeds about five character heights:
    a name and its number in a list stay together, a title and a side panel next to it do not."""
    if not words:
        return []
    hs = sorted(w[5] - w[3] for w in words)
    gap = max(5 * hs[len(hs) // 2], 30)
    segs, cur = [], [words[0]]
    for w in words[1:]:
        if w[2] - cur[-1][4] > gap:
            segs.append(cur)
            cur = []
        cur.append(w)
    segs.append(cur)
    return segs


MIN_LINE_CONF = 0.5     # lines OCR read with lower confidence stay in the full text but are never quoted alone
_BULLETS = {"•", "·", "¢", "©", "@", "«", "»", "*", "-", "–", "e", "o", "°", "+", "‘+", "+‘", "®", "»»"}


def _drop_bullet(seg):
    """A list bullet is read by OCR as a stray symbol or a lone 'e' / 'o' before a capitalised word."""
    if len(seg) > 1 and seg[0][0] in _BULLETS and seg[1][0][:1].isupper():
        return seg[1:]
    return seg


def _join_wrapped(blines) -> str:
    """Block text: a line that wraps (no closing punctuation, next line starts in lower case) continues the
    same sentence, so it is joined with a space; other line breaks are kept."""
    out = ""
    for k, l in enumerate(blines):
        t = l["text"]
        if k == 0:
            out = t
        elif out[-1:] not in ".:;!?" and t[:1].islower():
            out += " " + t
        else:
            out += "\n" + t
    return out.strip()


def _mostly_figures(t: str) -> bool:
    chars = [c for c in t if not c.isspace()]
    return bool(chars) and sum(c.isdigit() for c in chars) / len(chars) >= 0.5


def _visual_rows(lines):
    """Lists laid out in two columns (name | register number, item | price): a text line and a short value
    with a figure, on the same row, in the next column to the right, read as one line."""
    out = []
    for l in lines:
        if l["conf"] < MIN_LINE_CONF or any(c.isdigit() for c in l["text"]):
            continue
        h = l["y1"] - l["y0"]
        yc = (l["y0"] + l["y1"]) / 2
        best = None
        for r in lines:
            rh = r["y1"] - r["y0"]
            gap = r["x0"] - l["x1"]
            if (r is l or r["conf"] < MIN_LINE_CONF
                    or not _mostly_figures(r["text"]) or len(r["text"].split()) > 3
                    or not (0 < gap < 20 * max(h, 8)) or not (0.6 < rh / max(h, 1) < 1.6)
                    or abs((r["y0"] + r["y1"]) / 2 - yc) > 0.4 * max(h, 8)):
                continue
            if best is None or gap < best[0]:
                best = (gap, r)
        if best:
            r = best[1]
            out.append((f"{l['text']} {r['text']}", (l["x0"], min(l["y0"], r["y0"]), r["x1"], max(l["y1"], r["y1"]))))
    return out


def _column_blocks(lines):
    """Group lines into blocks: a line joins the block whose last line it overlaps horizontally and sits just
    below (within about one line height). Keeps side panels, columns and cards as separate blocks."""
    blocks = []
    for l in sorted(lines, key=lambda l: (l["y0"], l["x0"])):
        h = max(l["y1"] - l["y0"], 8)
        best = None
        for b in blocks:
            last = b[-1]
            overlap = min(l["x1"], last["x1"]) - max(l["x0"], last["x0"])
            narrow = min(l["x1"] - l["x0"], last["x1"] - last["x0"])
            gap = l["y0"] - last["y1"]
            if -h / 2 <= gap <= 1.3 * h and (overlap > 0.3 * narrow or abs(l["x0"] - last["x0"]) < 1.5 * h):
                if best is None or gap < best[0]:
                    best = (gap, b)
        if best:
            best[1].append(l)
        else:
            blocks.append([l])
    return blocks


class ImageProcessor(ModalityProcessor):
    name = "image"

    def __init__(self):
        setup_tesseract()

    def process(self, fp: str, doc_id: str) -> ProcessorResult:
        setup_tesseract()
        units: list[EvidenceUnit] = []
        warns: list[ProcessingWarning] = []

        try:
            from PIL import ImageOps
            img = Image.open(fp)
            img.load()
            img = ImageOps.exif_transpose(img)
            w, h = img.size
        except Exception as e:
            warns.append(ProcessingWarning(code="image_open_fail", message=f"Failed to open image: {e}", severity="error"))
            return ProcessorResult(evidence_units=[], warnings=warns)

        # Whole image unit
        units.append(EvidenceUnit(
            document_id=doc_id,
            modality=Modality.IMAGE,
            source_type="image_whole",
            text=f"[image: {w}x{h}px format={getattr(img, 'format', 'IMAGE')}]",
            bbox=BoundingBox(x0=0, y0=0, x1=w, y1=h, unit="pixels"),
            extraction_method="pillow",
            extraction_confidence=1.0
        ))

        # OCR via pytesseract
        try:
            data, scale, ocr_img = self._ocr(img)
        except Exception as e:
            warns.append(ProcessingWarning(
                code="ocr_unavailable",
                message=f"Tesseract OCR failed or executable not found: {e}",
                severity="error"
            ))
            return ProcessorResult(evidence_units=units, warnings=warns)

        # Parse word-level detections into lines. A Tesseract "line" can run across columns (a poster title next
        # to a side panel); it is split wherever the gap between words is much wider than a word space.
        lines = []
        n = len(data.get("text", []))
        i = 0
        while i < n:
            if not data["text"][i].strip():
                i += 1
                continue
            ln, block_num = data["line_num"][i], data["block_num"][i]
            words = []
            while i < n and data["line_num"][i] == ln and data["block_num"][i] == block_num:
                w_txt = data["text"][i].strip()
                if w_txt:
                    try:
                        c = float(data["conf"][i])
                    except (ValueError, TypeError):
                        c = -1
                    x, y, bw, bh = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
                    words.append((w_txt, c, x, y, x + bw, y + bh))
                i += 1
            for seg in _split_at_gaps(words):
                seg = _drop_bullet(seg)
                if not seg:
                    continue
                confs = [wd[1] for wd in seg if wd[1] >= 0]
                lines.append({
                    "text": " ".join(wd[0] for wd in seg),
                    "block_num": block_num, "line_num": ln,
                    "conf": (sum(confs) / len(confs) / 100.0) if confs else 0.5,
                    "x0": min(wd[2] for wd in seg), "y0": min(wd[3] for wd in seg),
                    "x1": max(wd[4] for wd in seg), "y1": max(wd[5] for wd in seg),
                })

        if not lines:
            warns.append(ProcessingWarning(code="ocr_empty", message="No text detected in image", severity="info"))
            return ProcessorResult(evidence_units=units, warnings=warns)

        # 1. Single-line key-value lines ("Label: value", "Label - value"), tight line-level box
        for l in lines:
            lt = l["text"]
            if l["conf"] < MIN_LINE_CONF:
                continue
            if len(lt) >= 4 and (any(sep in lt for sep in (":", " - ", " – ")) or _LABEL_VALUE.match(lt)):
                units.append(EvidenceUnit(
                    document_id=doc_id, modality=Modality.IMAGE, source_type="image_key_value", text=lt,
                    bbox=BoundingBox(x0=l["x0"], y0=l["y0"], x1=l["x1"], y1=l["y1"], unit="pixels"),
                    extraction_method="tesseract.key_value_line", extraction_confidence=round(l["conf"], 3)))

        # 2. Text blocks: lines stacked in the same column (overlapping horizontally, close vertically)
        for blines in _column_blocks(lines):
            bt = _join_wrapped(blines)
            if len(bt) < 2:
                continue
            units.append(EvidenceUnit(
                document_id=doc_id, modality=Modality.IMAGE, source_type="image_ocr_block", text=bt,
                bbox=BoundingBox(x0=min(l["x0"] for l in blines), y0=min(l["y0"] for l in blines),
                                 x1=max(l["x1"] for l in blines), y1=max(l["y1"] for l in blines), unit="pixels"),
                extraction_method="tesseract.column_block",
                extraction_confidence=round(sum(l["conf"] for l in blines) / len(blines), 3)))

        # 3. Key-value / metric vertical proximity detection
        # Often a label is directly above a number within the same column
        for i, l1 in enumerate(lines):
            t1 = l1["text"]
            for l2 in lines[i+1:i+12]:
                dy = l2["y0"] - l1["y1"]
                dx = abs(l1["x0"] - l2["x0"])
                if 0 <= dy <= 45 and dx < 80:
                    combined = f"{t1}: {l2['text']}"
                    if any(c.isdigit() for c in l2["text"]) and not any(c.isdigit() for c in t1) \
                            and min(l1["conf"], l2["conf"]) >= MIN_LINE_CONF:
                        units.append(EvidenceUnit(
                            document_id=doc_id,
                            modality=Modality.IMAGE,
                            source_type="image_metric_pair",
                            text=combined,
                            bbox=BoundingBox(
                                x0=min(l1["x0"], l2["x0"]),
                                y0=l1["y0"],
                                x1=max(l1["x1"], l2["x1"]),
                                y1=l2["y1"],
                                unit="pixels"
                            ),
                            extraction_method="tesseract.metric_association",
                            extraction_confidence=round((l1["conf"] + l2["conf"]) / 2, 3)
                        ))

        # 3a. Visual rows: words on the same row in adjacent columns ("Tanneru Sutej" | "2300031934") belong together
        for txt, box in _visual_rows(lines):
            units.append(EvidenceUnit(
                document_id=doc_id, modality=Modality.IMAGE, source_type="image_row", text=txt,
                bbox=BoundingBox(x0=box[0], y0=box[1], x1=box[2], y1=box[3], unit="pixels"),
                extraction_method="tesseract.visual_row", extraction_confidence=0.75))

        # 3b. Table reconstruction: words regrouped into visual rows and cells, so column-wise OCR blocks
        #     ("Operations", "120", "108", "90.0%") become "Operations | 120 | 108 | 90.0%".
        rebuilt = self._tables(data, ocr_img, scale)
        kpi_centres = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for k, _, b in rebuilt if k == "image_metric_pair"]

        def merges_cards(u):  # a line-based pair spanning two KPI cards ("PENDING COMPLETION RATE: 27 89.6%")
            b = u.bbox
            return sum(1 for x, y in kpi_centres if b.x0 <= x <= b.x1 and b.y0 <= y <= b.y1) >= 2
        units = [u for u in units if not (u.source_type == "image_metric_pair" and merges_cards(u))]
        seen_pairs = {u.text for u in units if u.source_type == "image_metric_pair"}
        for kind, tbl, box in rebuilt:
            if tbl in seen_pairs:
                continue
            seen_pairs.add(tbl)
            units.append(EvidenceUnit(
                document_id=doc_id, modality=Modality.IMAGE, source_type=kind, text=tbl,
                bbox=BoundingBox(x0=box[0], y0=box[1], x1=box[2], y1=box[3], unit="pixels"),
                extraction_method="tesseract.row_reconstruction", extraction_confidence=0.8))

        # 4. Full OCR text of the image
        all_text = "\n".join(l["text"] for l in lines).strip()
        if all_text:
            units.append(EvidenceUnit(
                document_id=doc_id,
                modality=Modality.IMAGE,
                source_type="image_full_ocr",
                text=all_text,
                bbox=BoundingBox(x0=0, y0=0, x1=w, y1=h, unit="pixels"),
                extraction_method="tesseract.full_page",
                extraction_confidence=round(sum(l["conf"] for l in lines) / len(lines), 3)
            ))

        # 4. Grounded visual description of the image content
        desc = self._generate_grounded_description(fp, img, lines, all_text)
        if desc:
            units.append(EvidenceUnit(
                document_id=doc_id,
                modality=Modality.IMAGE,
                source_type="image_visual_description",
                text=desc,
                bbox=BoundingBox(x0=0, y0=0, x1=w, y1=h, unit="pixels"),
                extraction_method="grounded_layout_synthesis",
                extraction_confidence=0.9
            ))

        return ProcessorResult(evidence_units=units, warnings=warns)

    @classmethod
    def _tables(self, d, img=None, scale: float = 1.0) -> list[tuple[str, str, tuple]]:
        words = [(d["left"][i], d["top"][i], d["width"][i], d["height"][i], d["text"][i].strip())
                 for i in range(len(d.get("text", []))) if d["text"][i].strip()]
        if len(words) < 6:
            return []
        hs = sorted(w[3] for w in words)
        lh = max(hs[len(hs) // 2], 6)
        rows: list[list] = []
        for w in sorted(words, key=lambda w: w[1] + w[3] / 2):
            yc = w[1] + w[3] / 2
            if rows and abs(rows[-1][0] - yc) <= lh * 0.6:
                rows[-1][1].append(w)
            else:
                rows.append([yc, [w]])
        cell_rows = []
        for yc, ws in rows:
            ws.sort(key=lambda w: w[0])
            cells, cur, last_x1 = [], [ws[0]], ws[0][0] + ws[0][2]
            for w in ws[1:]:
                if w[0] - last_x1 > lh * 1.0:
                    cells.append(cur)
                    cur = []
                cur.append(w)
                last_x1 = w[0] + w[2]
            cells.append(cur)
            cell_rows.append((yc, [(" ".join(x[4] for x in c), c[0][0], max(x[0] + x[2] for x in c)) for c in cells],
                              ws))
        # A header row (>= 3 cells, no digits) followed by >= 2 rows with figures; body cells are mapped to the
        # header column they sit under. A cell OCR skipped is re-read from its crop; if still unreadable it says so.
        out, i = [], 0
        while i < len(cell_rows):
            yc, hdr, _ = cell_rows[i]
            if len(hdr) < 2 or any(ch.isdigit() for c in hdr for ch in c[0]):
                i += 1
                continue
            cols = [(c[1], c[2]) for c in hdr]
            body, j, last = [], i + 1, yc
            while j < len(cell_rows) and cell_rows[j][0] - last < lh * 6:
                r = cell_rows[j][1]
                if not (2 <= len(r) <= len(cols)) or not any(ch.isdigit() for c in r for ch in c[0]):
                    break
                slots = [None] * len(cols)
                for (txt, x0, x1), k in zip(r, self._align(r, cols)):
                    slots[k] = txt
                for k, v in enumerate(slots):
                    if v is None:
                        x1 = cols[k + 1][0] - 4 if k + 1 < len(cols) else cols[k][1] + lh * 4
                        slots[k] = self._reread(img, scale, cols[k][0] - 4, cell_rows[j][0] - lh, x1, cell_rows[j][0] + lh) \
                            if img is not None else None
                        slots[k] = slots[k] or "(unreadable)"
                body.append((cell_rows[j][0], slots, cell_rows[j][2]))
                last = cell_rows[j][0]
                j += 1
            if len(body) == 1 and len(hdr) >= 2:
                # KPI cards: a row of labels directly above a row of figures -> one "label: value" per column
                for k, (label, x0, x1) in enumerate(hdr):
                    val = body[0][1][k]
                    if val and val != "(unreadable)" and any(ch.isdigit() for ch in val):
                        ws = [w for w in cell_rows[i][2] + body[0][2] if x0 - lh <= w[0] <= x1 + lh * 4]
                        out.append(("image_metric_pair", f"{label}: {val}",
                                    (min(w[0] for w in ws), min(w[1] for w in ws),
                                     max(w[0] + w[2] for w in ws), max(w[1] + w[3] for w in ws))))
                i = j
                continue
            unread = sum(1 for r in body for c in r[1] if c == "(unreadable)")
            if unread > 0.25 * sum(len(r[1]) for r in body):
                i = j                       # too many cells unread: not a table worth quoting
                continue
            if len(body) >= 2 and len(hdr) >= 3:
                txt = "\n".join(["| " + " | ".join(c[0] for c in hdr) + " |"] +
                                 ["| " + " | ".join(r[1]) + " |" for r in body])
                ws = cell_rows[i][2] + [w for r in body for w in r[2]]
                out.append(("image_table", txt, (min(w[0] for w in ws), min(w[1] for w in ws),
                                  max(w[0] + w[2] for w in ws), max(w[1] + w[3] for w in ws))))
                i = j
            else:
                i += 1
        return out

    @staticmethod
    def _align(cells, cols) -> list[int]:
        """Monotonic left-to-right assignment of body cells to header columns by nearest left edge, right edge or
        centre (labels are left-aligned, figures usually right-aligned)."""
        def cost(c, h):
            return min(abs(c[1] - h[0]), abs(c[2] - h[1]), abs((c[1] + c[2]) / 2 - (h[0] + h[1]) / 2))
        n, m = len(cells), len(cols)
        best = {}  # (i, j) -> (cost, path)

        def go(i, j):
            if i == n:
                return 0.0, []
            if m - j < n - i:
                return float("inf"), []
            if (i, j) not in best:
                take_c, take_p = go(i + 1, j + 1)
                skip_c, skip_p = go(i, j + 1)
                take_c += cost(cells[i], cols[j])
                best[(i, j)] = (take_c, [j] + take_p) if take_c <= skip_c else (skip_c, skip_p)
            return best[(i, j)]
        return go(0, 0)[1]

    @staticmethod
    def _reread(img, scale, x0, y0, x1, y1) -> str | None:
        """Single-line OCR of one table cell (short labels such as 'IT' are often skipped in full-page mode)."""
        try:
            box = tuple(int(v * scale) for v in (max(0, x0), max(0, y0), x1, y1))
            crop = img.crop(box)
            crop = crop.resize((crop.width * 3, crop.height * 3), Image.LANCZOS)
            t = pytesseract.image_to_string(crop, config="--psm 7").strip()
            t = re.sub(r"[^\w%.,&/() -]", "", t).strip()
            # labels only: a re-read figure from a partial crop is not trustworthy, so figures stay "(unreadable)"
            return t if 1 <= len(t) <= 40 and any(ch.isalpha() for ch in t) and not any(ch.isdigit() for ch in t) else None
        except Exception:
            return None

    @staticmethod
    def _ocr(img: Image.Image):
        """OCR on a cleaned copy (grayscale, autocontrast). Images whose text is small (median word height under
        14 px, e.g. posters and dense slides) are read again at 2x; boxes are mapped back to original pixels."""
        from PIL import ImageOps
        g = img.convert("RGB") if img.mode not in ("RGB", "L") else img
        g = ImageOps.autocontrast(g.convert("L"))
        d = pytesseract.image_to_data(g, output_type=pytesseract.Output.DICT, config="--psm 3")
        hs = sorted(d["height"][i] for i in range(len(d["text"])) if d["text"][i].strip())
        scale = 1.0
        if hs and hs[len(hs) // 2] < 14 and max(g.size) < 4000:
            scale = 2.0
            g = g.resize((int(g.width * scale), int(g.height * scale)), Image.LANCZOS)
            d = pytesseract.image_to_data(g, output_type=pytesseract.Output.DICT, config="--psm 3")
            for k in ("left", "top", "width", "height"):
                d[k] = [int(v / scale) for v in d[k]]
        return d, scale, g

    def _generate_grounded_description(self, fp: str, img: Image.Image, lines: list[dict], full_text: str) -> str:
        """Layout summary built only from text OCR actually read: the top line as title, numeric lines as metrics."""
        w, h = img.size
        top_lines = [l["text"] for l in sorted(lines, key=lambda l: l["y0"]) if l["y0"] < h * 0.25 and len(l["text"]) > 3]
        title = top_lines[0] if top_lines else None
        metrics = [l["text"] for l in lines if any(c.isdigit() for c in l["text"]) and any(c.isalpha() for c in l["text"])]
        parts = [f"Image{f' titled {title!r}' if title else ''} ({w}x{h} pixels) with {len(lines)} lines of readable text."]
        if metrics:
            parts.append("Lines with figures: " + "; ".join(metrics[:12]) + ".")
        return " ".join(parts)

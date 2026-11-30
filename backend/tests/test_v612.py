"""v6.1.2: poster-style OCR layout (columns, name | number rows, bullets, wrapped lines) and the
second-passage rule for compound nouns ("project guide")."""
import shutil

import pytest

from app.ingestion.image_processor import (MIN_LINE_CONF, _column_blocks, _drop_bullet, _join_wrapped,
                                           _split_at_gaps, _visual_rows)
from app.reasoning.extractive import EvidenceSynthesisProvider
from app.schemas import EvidenceUnit, Modality


def line(text, x0, y0, x1, y1, block, conf=0.9):
    return {"text": text, "block_num": block, "line_num": 1, "conf": conf, "x0": x0, "y0": y0, "x1": x1, "y1": y1}


def word(t, x0, x1, y0=100, y1=120, c=90):
    return (t, c, x0, y0, x1, y1)


class TestLayoutHelpers:
    def test_split_at_gaps_separates_side_panel(self):
        ws = [word("Quarterly", 10, 90), word("Report", 95, 150), word("Contact", 600, 660)]
        segs = _split_at_gaps(ws)
        assert [[w[0] for w in s] for s in segs] == [["Quarterly", "Report"], ["Contact"]]

    def test_split_keeps_ordinary_spacing(self):
        ws = [word("Name", 10, 60), word("Value", 70, 120)]
        assert len(_split_at_gaps(ws)) == 1

    def test_drop_bullet(self):
        assert [w[0] for w in _drop_bullet([word("e", 0, 5), word("Alpha", 10, 50)])] == ["Alpha"]
        assert [w[0] for w in _drop_bullet([word("•", 0, 5), word("Beta", 10, 50)])] == ["Beta"]
        # a real lower-case word before another word is kept
        assert [w[0] for w in _drop_bullet([word("e", 0, 5), word("mail", 10, 50)])] == ["e", "mail"]

    def test_join_wrapped(self):
        ls = [{"text": "The system answers questions"}, {"text": "from enterprise documents."}, {"text": "Next point"}]
        assert _join_wrapped(ls) == "The system answers questions from enterprise documents.\nNext point"

    def test_visual_rows_pairs_name_with_number(self):
        ls = [line("Asha Verma", 100, 200, 260, 220, block=1), line("1234567890", 400, 201, 520, 219, block=2),
              line("Ravi Kumar", 100, 230, 250, 250, block=1), line("1234567891", 400, 231, 520, 249, block=2)]
        rows = [t for t, _ in _visual_rows(ls)]
        assert rows == ["Asha Verma 1234567890", "Ravi Kumar 1234567891"]

    def test_visual_rows_ignores_other_rows_and_low_confidence(self):
        ls = [line("Asha Verma", 100, 200, 260, 220, block=1),
              line("1234567890", 400, 260, 520, 280, block=2),                       # a different row
              line("Ravi Kumar", 100, 300, 250, 320, block=1),
              line("9876543210", 400, 301, 520, 319, block=2, conf=MIN_LINE_CONF / 2)]  # unreliable read
        assert _visual_rows(ls) == []

    def test_column_blocks_keep_columns_apart(self):
        ls = [line("Left one", 10, 10, 200, 30, 1), line("Left two", 10, 35, 200, 55, 1),
              line("Right one", 600, 10, 800, 30, 1), line("Right two", 600, 35, 800, 55, 1)]
        blocks = [[l["text"] for l in b] for b in _column_blocks(ls)]
        assert sorted(blocks) == [["Left one", "Left two"], ["Right one", "Right two"]]


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")
def test_two_column_image_rows(tmp_path):
    from PIL import Image, ImageDraw, ImageFont
    from app.ingestion.image_processor import ImageProcessor
    img = Image.new("RGB", (1400, 500), "white")
    d = ImageDraw.Draw(img)
    f = None
    for name in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf", "LiberationSans-Regular.ttf"):
        try:
            f = ImageFont.truetype(name, 34)
            break
        except OSError:
            continue
    if f is None:
        try:
            f = ImageFont.load_default(size=34)     # Pillow 10.1+
        except TypeError:
            pytest.skip("no scalable font available")
    d.text((60, 60), "Members", font=f, fill="black")
    for k, (n, num) in enumerate([("Asha Verma", "4410022001"), ("Ravi Kumar", "4410022002")]):
        d.text((60, 160 + 80 * k), n, font=f, fill="black")
        d.text((700, 160 + 80 * k), num, font=f, fill="black")
    p = tmp_path / "members.png"
    img.save(p)
    res = ImageProcessor().process(str(p), "doc1")
    rows = [u.text for u in res.evidence_units if u.source_type == "image_row"]
    assert any("Asha Verma" in r and "4410022001" in r for r in rows)


def unit(text, i):
    return EvidenceUnit(document_id="d1", modality=Modality.IMAGE, source_type="image_ocr_block", text=text,
                        extraction_method="test", evidence_id=f"ev_{i}")


class TestSecondPassage:
    def test_modifier_term_does_not_add_unrelated_line(self):
        ev = [unit("Mentor: Dr. A. Rao", 1), unit("B.Tech Project", 2), unit("Project scope and goals", 3)]
        r = EvidenceSynthesisProvider()._sentences("Who is listed as the project mentor?", ev)
        assert len(r.claims) == 1 and "Rao" in r.claims[0].text

    def test_missing_head_term_still_adds_second_passage(self):
        ev = [unit("Welcome to the safety training module.", 1), unit("Step one is to locate the nearest exit.", 2),
              unit("Step two is to alert your supervisor.", 3)]
        r = EvidenceSynthesisProvider()._sentences("What are the steps in the training?", ev)
        assert any("step" in c.text.lower() for c in r.claims)

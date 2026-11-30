"""v6.1: Office documents, cached search index (same scores as the reference libraries), questions answered
across several documents, per-question outcomes, and audit records that show the cited sources."""
import math, random
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from tests.conftest import fixture_path
from app import storage
from app.indexing import index_cache
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def office_files(tmp_path_factory):
    import docx, openpyxl
    from docx.shared import Inches
    from pptx import Presentation
    from pptx.util import Inches as PI
    d = tmp_path_factory.mktemp("office")

    w = docx.Document()
    w.add_heading("Remote Work Policy", 0)
    w.add_heading("Eligibility", 1)
    w.add_paragraph("Employees become eligible for remote work after completing 90 days of service.")
    w.add_heading("Equipment", 1)
    w.add_paragraph("The company provides a laptop and reimburses internet costs up to 1,200 INR per month.")
    t = w.add_table(rows=3, cols=3)
    for r, row in enumerate([["Grade", "Remote days per week", "Approver"], ["G1-G3", "2", "Team Lead"],
                             ["G4-G6", "3", "Department Head"]]):
        for c, v in enumerate(row):
            t.cell(r, c).text = v
    w.add_heading("Dashboard snapshot", 1)
    w.add_picture(str(fixture_path("02_Operations_Dashboard.png")), width=Inches(6))
    w.sections[0].footer.paragraphs[0].text = "Document HR-RW-07 version 3"
    w.save(d / "Remote_Work_Policy.docx")

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Budget 2026"
    ws.append(["Department", "Budget (INR lakh)", "Spent (INR lakh)"])
    for row in [("Marketing", 120, 95), ("Engineering", 340, 310), ("Finance", 60, 41), ("Legal", 45, 44)]:
        ws.append(row)
    ws2 = wb.create_sheet("Vendors")
    ws2.append(["Vendor", "Contract end"])
    ws2.append(["Northwind", "2027-03-31"])
    wb.save(d / "Budget_2026.xlsx")

    p = Presentation()
    s1 = p.slides.add_slide(p.slide_layouts[1])
    s1.shapes.title.text = "Quarterly business review"
    s1.placeholders[1].text = "Revenue grew 18% quarter on quarter."
    s2 = p.slides.add_slide(p.slide_layouts[5])
    s2.shapes.title.text = "Regional performance"
    tb = s2.shapes.add_table(3, 2, PI(1), PI(2), PI(6), PI(1.5)).table
    for r, row in enumerate([["Region", "Orders"], ["North", "1,240"], ["South", "980"]]):
        for c, v in enumerate(row):
            tb.cell(r, c).text = v
    s3 = p.slides.add_slide(p.slide_layouts[1])
    s3.shapes.title.text = "Next steps"
    s3.placeholders[1].text = "Open the Kochi warehouse in March."
    s3.notes_slide.notes_text_frame.text = "The Kochi warehouse needs 14 new staff before opening."
    p.save(d / "QBR_Q3.pptx")
    return d


def _user(c, name):
    r = c.post("/api/auth/signup", json={"username": name, "password": "correct-horse-9"})
    return {"Authorization": f"Bearer {r.json()['token']}"}


def _up(c, h, path):
    r = c.post("/api/upload", headers=h, files={"file": (Path(path).name, Path(path).read_bytes())}, data={"wait": "true"})
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "ready", r.json()
    return r.json()["document_id"]


def _ask(c, h, q, ids):
    return c.post("/api/query", headers=h, json={"query": q, "document_ids": ids}).json()


# ----------------------------------------------------------------------------- Office formats
class TestOffice:
    def test_word(self, client, office_files):
        h = _user(client, "off_word")
        did = _up(client, h, office_files / "Remote_Work_Policy.docx")
        a = _ask(client, h, "When do employees become eligible for remote work?", [did])
        assert a["status"] == "answered" and "90 days" in a["answer_text"]
        assert "Eligibility" in a["citations"][0]["location"] and "paragraph" in a["citations"][0]["location"]
        a = _ask(client, h, "How many remote days per week for G4-G6?", [did])
        assert a["status"] == "answered" and "3" in a["answer_text"], a["answer_text"]
        a = _ask(client, h, "Which department has the highest completion rate?", [did])   # OCR of the embedded picture
        assert a["status"] == "answered" and "IT" in a["answer_text"], a["answer_text"]
        a = _ask(client, h, "What is the document version?", [did])                      # footer
        assert "version 3" in a["answer_text"]

    def test_excel(self, client, office_files):
        h = _user(client, "off_xlsx")
        did = _up(client, h, office_files / "Budget_2026.xlsx")
        a = _ask(client, h, "Which department has the highest budget?", [did])
        assert a["status"] == "answered" and "Engineering" in a["answer_text"], a["answer_text"]
        assert "sheet 'Budget 2026'" in a["citations"][0]["location"]
        a = _ask(client, h, "When does the Northwind contract end?", [did])
        assert "2027-03-31" in a["answer_text"]

    def test_powerpoint(self, client, office_files):
        h = _user(client, "off_pptx")
        did = _up(client, h, office_files / "QBR_Q3.pptx")
        a = _ask(client, h, "How much did revenue grow?", [did])
        assert a["status"] == "answered" and "18%" in a["answer_text"] and "slide 1" in a["citations"][0]["location"]
        a = _ask(client, h, "How many new staff does the Kochi warehouse need?", [did])   # speaker notes
        assert "14" in a["answer_text"] and "slide 3" in a["citations"][0]["location"]
        a = _ask(client, h, "Which region has the most orders?", [did])
        assert "North" in a["answer_text"], a["answer_text"]

    @pytest.mark.parametrize("name", ["old.doc", "old.xls", "old.ppt"])
    def test_legacy_office_refused_with_advice(self, client, name):
        h = _user(client, "off_legacy_" + name[-3:])
        r = client.post("/api/upload", headers=h, files={"file": (name, b"\xd0\xcf\x11\xe0" + b"\0" * 100)})
        assert r.status_code == 415 and "Save As" in r.json()["detail"]

    def test_fake_docx_refused(self, client):
        h = _user(client, "off_fake")
        r = client.post("/api/upload", headers=h, files={"file": ("x.docx", b"plain text, not a zip")})
        assert r.status_code == 415


# ----------------------------------------------------------------------------- answers across documents
class TestAcrossDocuments:
    def test_two_documents_one_message(self, client, office_files):
        h = _user(client, "x_docs")
        a_id = _up(client, h, office_files / "Remote_Work_Policy.docx")
        b_id = _up(client, h, office_files / "Budget_2026.xlsx")
        a = _ask(client, h, "When do employees become eligible for remote work? Which department has the highest budget?",
                 [a_id, b_id])
        assert a["status"] == "answered"
        assert {c["document_id"] for c in a["citations"]} == {a_id, b_id}
        assert [p["answered"] for p in a["parts"]] == [True, True]
        assert a["parts"][0]["document_ids"] == [a_id] and a["parts"][1]["document_ids"] == [b_id]

    def test_unanswered_part_is_reported(self, client, office_files):
        h = _user(client, "x_partial")
        did = _up(client, h, office_files / "Remote_Work_Policy.docx")
        a = _ask(client, h, "When do employees become eligible for remote work? What is the parking fee for visitors?", [did])
        assert [p["answered"] for p in a["parts"]] == [True, False]
        assert "Not answered" in a["answer_text"] and "parking" in a["answer_text"]
        assert a["gate_explanation"].startswith("Answered 1 of 2")

    def test_history_lists_cited_sources_only(self, client, office_files):
        h = _user(client, "x_hist")
        a_id = _up(client, h, office_files / "Remote_Work_Policy.docx")
        _up(client, h, office_files / "QBR_Q3.pptx")
        _ask(client, h, "When do employees become eligible for remote work?", None)
        rec = client.get("/api/history", headers=h).json()[0]
        assert [s["document_id"] for s in rec["sources"]] == [a_id]
        assert rec["searched_count"] == 2 and rec["sources"][0]["locations"]


# ----------------------------------------------------------------------------- cached index
class TestIndexCache:
    def test_scores_match_reference_libraries(self):
        from rank_bm25 import BM25Okapi
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        from app.indexing.retriever import _stem, _tok
        from app.schemas import DocumentRecord, EvidenceUnit, Modality
        rnd = random.Random(3)
        words = "policy approval travel claim days limit vendor invoice payment amount staff manager site record".split()
        ids = []
        for k in range(3):
            d = DocumentRecord(filename=f"c{k}.txt", modality=Modality.TEXT, mime_type="text/plain", size_bytes=1,
                               sha256=f"cache{k}", user_id="u_cache", status="ready")
            storage.save_document(d)
            storage.save_evidence([EvidenceUnit(document_id=d.document_id, modality=Modality.TEXT, source_type="t",
                                                extraction_method="t",
                                                text=" ".join(rnd.choice(words) for _ in range(rnd.randint(4, 20))))
                                   for _ in range(40)])
            ids.append(d.document_id)
        idx = index_cache.scope_index(ids)
        texts = [u.text for u in idx.search_units]
        q = "approval limit for vendor invoice payment"
        qs = [_stem(w) for w in _tok(q)]
        ref = BM25Okapi([[_stem(w) for w in _tok(t)] for t in texts]).get_scores(qs)
        got = idx.bm25(qs)
        assert all(math.isclose(ref[i], got.get(i, 0.0), abs_tol=1e-9) for i in range(len(texts)))
        vec = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=1)
        X = vec.fit_transform(texts)
        sims = cosine_similarity(vec.transform([q]), X)[0]
        got_t = idx.tfidf(q)
        assert all(math.isclose(sims[i], got_t.get(i, 0.0), abs_tol=1e-9) for i in range(len(texts)))

    def test_cache_follows_uploads_and_deletes(self, client):
        h = _user(client, "x_cache")
        r = client.post("/api/upload", headers=h, files={"file": ("a.txt", b"The badge renewal period is 18 months.")},
                        data={"wait": "true"})
        did = r.json()["document_id"]
        assert "18 months" in _ask(client, h, "What is the badge renewal period?", None)["answer_text"]
        client.delete(f"/api/documents/{did}", headers=h)
        client.post("/api/upload", headers=h, files={"file": ("b.txt", b"The badge renewal period is 24 months.")},
                    data={"wait": "true"})
        a = _ask(client, h, "What is the badge renewal period?", None)
        assert "24 months" in a["answer_text"] and "18 months" not in a["answer_text"]


def test_processor_message_reaches_the_user(monkeypatch):
    """A processor's own explanation (e.g. 'no recognizable speech') is shown, not a generic error. Runs without
    the Whisper model, so the beep-only audio case is covered on every machine."""
    from app.ingestion import pipeline as P

    class NoSpeech:
        def process(self, fp, did):
            raise RuntimeError("Audio decoded successfully, but contains no recognizable speech or spoken words.")
    monkeypatch.setitem(P._PROC, P.Modality.AUDIO, NoSpeech())
    doc = P.ingest_file("tone.wav", fixture_path("03_Operations_Meeting.wav").read_bytes(), "u_tone_msg")
    assert doc.status == "failed" and "no recognizable speech" in doc.processing_error.lower()


@pytest.mark.parametrize("text,n", [("Academic Year 2026-27 Guide: Dr. D. Srinivasa Rao", 1),
                                    ("Approved by Prof. K. Amarendra. Training is required every 12 months.", 2),
                                    ("Pay e.g. invoices within 45 days. Late fees apply.", 2)])
def test_titles_and_initials_do_not_end_sentences(text, n):
    from app.reasoning.text_utils import sentences
    assert len(sentences(text)) == n


def test_guide_name_is_answered_in_full():
    from app.reasoning.pipeline import QueryPipeline
    from app.reasoning.providers import EvidenceSynthesisProvider
    from app.schemas import DocumentRecord, EvidenceUnit, Modality, QueryRequest
    d = DocumentRecord(filename="poster.png", modality=Modality.IMAGE, mime_type="image/png", size_bytes=1,
                       sha256="poster_guide", user_id="u_guide", status="ready")
    storage.save_document(d)
    storage.save_evidence([EvidenceUnit(document_id=d.document_id, modality=Modality.IMAGE, source_type="image_ocr_line",
                                        text="B.Tech Capstone Project | Academic Year 2026-27 Guide: Dr. D. Srinivasa Rao",
                                        extraction_method="test")])
    r = QueryPipeline(EvidenceSynthesisProvider()).answer(QueryRequest(query="Who is listed as the project guide?"), "u_guide")
    assert "Srinivasa Rao" in r.answer_text, r.answer_text


def test_page_is_never_served_from_an_old_cache(client):
    assert "no-cache" in client.get("/").headers.get("cache-control", "")


def test_transcription_survives_vad_failure_and_drops_no_speech(monkeypatch):
    """If voice-activity detection cannot run (onnxruntime on some Windows set-ups), the file is transcribed
    without it; segments Whisper rates as no-speech are dropped, so tones are still rejected honestly."""
    from types import SimpleNamespace as S
    from app.ingestion import audio_processor as A

    class FakeWhisper:
        def __init__(self, segs):
            self.segs = segs

        def transcribe(self, audio, word_timestamps=False, vad_filter=True):
            import numpy as np
            assert isinstance(audio, np.ndarray) and audio.dtype == np.float32   # decoded by us, not by PyAV
            if vad_filter:
                raise OSError("DLL load failed while importing onnxruntime_pybind11_state")
            return iter(self.segs), S(language="en", language_probability=0.99)

    speech = [S(text="Refresher training is required every 12 months.", start=0.0, end=3.0, avg_logprob=-0.2,
                no_speech_prob=0.01)]
    monkeypatch.setattr(A, "_model", FakeWhisper(speech))
    r = A.AudioProcessor().process(str(fixture_path("03_Operations_Meeting.wav")), "d_vad")
    assert any("12 months" in u.text for u in r.evidence_units)
    assert any(w.code == "vad_unavailable" for w in r.warnings)

    noise = [S(text="Thank you.", start=0.0, end=2.0, avg_logprob=-1.4, no_speech_prob=0.9)]
    monkeypatch.setattr(A, "_model", FakeWhisper(noise))
    with pytest.raises(RuntimeError, match="no recognizable speech"):
        A.AudioProcessor().process(str(fixture_path("03_Operations_Meeting.wav")), "d_tone")


@pytest.mark.parametrize("use_ffmpeg", [True, False])
def test_audio_decoding_without_pyav(monkeypatch, use_ffmpeg):
    """faster-whisper's PyAV decoder breaks with PyAV 16+; audio is decoded by FFmpeg, or by the wave module."""
    import shutil, wave
    from app.ingestion import audio_processor as A
    if use_ffmpeg and not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    if not use_ffmpeg:
        monkeypatch.setattr(A.shutil, "which", lambda name: None)
    fp = str(fixture_path("03_Operations_Meeting.wav"))
    with wave.open(fp) as w:
        expected = int(w.getnframes() / w.getframerate() * A.SAMPLE_RATE)
    a = A.decode_audio(fp)
    assert a.dtype.name == "float32" and abs(len(a) - expected) <= A.SAMPLE_RATE // 100
    assert -1.0 <= float(a.min()) and float(a.max()) <= 1.0

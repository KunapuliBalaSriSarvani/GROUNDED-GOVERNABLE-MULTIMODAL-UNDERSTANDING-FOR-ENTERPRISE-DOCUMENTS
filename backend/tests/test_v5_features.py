"""Tests for v5: generic grounded answering, relevance gate, LLM grounding rules, security and the audit chain."""
import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from tests.conftest import fixture_path
from app import storage
from app.main import app, _limit
from app.ingestion.pipeline import ingest_file
from app.reasoning import intents as I
from app.reasoning.llm import LLMProvider
from app.reasoning.pipeline import QueryPipeline
from app.reasoning.providers import EvidenceSynthesisProvider
from app.schemas import AnswerStatus, DocumentRecord, EvidenceUnit, Modality, QueryRequest

PROVIDERS = Path(__file__).resolve().parent.parent / "app" / "reasoning"


def _doc(did, user, units, modality=Modality.TEXT, name="doc.txt"):
    storage.save_document(DocumentRecord(document_id=did, filename=name, modality=modality, mime_type="x",
                                         size_bytes=1, sha256=did, user_id=user, status="ready",
                                         evidence_unit_count=len(units)))
    storage.save_evidence(units)


def _audio(did, segs):
    return [EvidenceUnit(document_id=did, modality=Modality.AUDIO, source_type="audio_segment", text=t,
                         timestamp_start_ms=i * 5000, timestamp_end_ms=i * 5000 + 5000,
                         extraction_method="test") for i, t in enumerate(segs)]


class TestNoHardCodedAnswers:
    def test_source_has_no_fixture_specific_strings(self):
        src = "".join(p.read_text(encoding="utf-8") for p in PROVIDERS.glob("*.py"))
        for s in ["Sarvani", "Koneru", "4820", "Samplolid", "OCS Safety", "89.6", "260"]:
            assert s not in src, f"document-specific string {s!r} found in reasoning code"


class TestIntents:
    @pytest.mark.parametrize("q,kind", [
        ("give me text of the wav file uploaded", I.DOCUMENT_TEXT),
        ("Transcribe the recording", I.DOCUMENT_TEXT),
        ("Summarize this document", I.SUMMARY),
        ("What value is displayed in the top-right section of the dashboard?", I.REGION),
        ("Which department has the highest completion rate?", I.SUPERLATIVE),
        ("What is the maximum duration of temporary emergency access?", I.QA),
        ("Which page contains the emergency contact information?", I.PAGE_LOCATION),
    ])
    def test_classify(self, q, kind):
        assert I.classify(q).kind == kind

    def test_split_questions(self):
        assert I.split_questions("what is the purpose? what is the policy id ?") == ["what is the purpose?", "what is the policy id?"]


class TestGroundedAnswering:
    def test_audio_sentences_rejoined_across_segments(self):
        _doc("aud_v5", "v5", _audio("aud_v5", ["Welcome to Acme, a free online resource for", "downloading sample files.",
                                               "Our office opens at nine."]), Modality.AUDIO, "talk.wav")
        r = QueryPipeline(EvidenceSynthesisProvider()).answer(QueryRequest(query="What kind of resource is Acme?", document_ids=["aud_v5"]), "v5")
        assert r.status.value.startswith("answered")
        assert "free online resource for downloading sample files" in r.answer_text
        assert len(r.citations) == 2

    def test_full_transcript_request(self):
        r = QueryPipeline(EvidenceSynthesisProvider()).answer(
            QueryRequest(query="give me the text of the audio file", document_ids=["aud_v5"]), "v5")
        assert r.intent == I.DOCUMENT_TEXT and r.status == AnswerStatus.ANSWERED
        assert "Our office opens at nine." in r.answer_text

    def test_supported_but_irrelevant_is_declined(self):
        _doc("pol_v5", "v5", [EvidenceUnit(document_id="pol_v5", modality=Modality.TEXT, source_type="text_chunk",
                                           text="Visitors must sign in at reception. The lab is open from 9 am to 5 pm.",
                                           extraction_method="test")])
        r = QueryPipeline(EvidenceSynthesisProvider()).answer(
            QueryRequest(query="What is the parking fee for visitors?", document_ids=["pol_v5"]), "v5")
        assert r.status.value.startswith("abstained")
        assert not r.citations

    def test_table_superlative_reports_ties(self):
        _doc("tab_v5", "v5", [EvidenceUnit(document_id="tab_v5", modality=Modality.PDF, source_type="pdf_table",
                                           text="Team | Staff | Pending\nNorth | 10 | 4\nSouth | 8 | 4\nEast | 5 | 1\nTotal | 23 | 9",
                                           page_number=1, extraction_method="test")], Modality.PDF, "t.pdf")
        r = QueryPipeline(EvidenceSynthesisProvider()).answer(
            QueryRequest(query="Which team has the most pending items?", document_ids=["tab_v5"]), "v5")
        assert "North and South have the highest Pending (4)" in r.answer_text

    def test_held_out_document_negatives(self):
        doc = ingest_file("booking.txt", fixture_path("H1_Lab_Equipment_Booking_Policy.txt").read_bytes(), "heldout")
        pipe = QueryPipeline(EvidenceSynthesisProvider())
        qs = json.loads(fixture_path("heldout_questions.json").read_text(encoding="utf-8"))
        for q in qs:
            r = pipe.answer(QueryRequest(query=q["q"], document_ids=[doc.document_id]), "heldout")
            if q["kind"] == "neg":
                assert r.status.value.startswith("abstained"), q["q"]
            else:
                assert any(g.lower() in r.answer_text.lower() for g in q["gold"]), (q["q"], r.answer_text)


class _FakeResp:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return {"choices": [{"message": {"content": json.dumps(self.payload)}}]}


class _FakeSession:
    def __init__(self, payload=None, status=200):
        self.payload, self.status = payload, status

    def post(self, *a, **k):
        return _FakeResp(self.payload, self.status)


class TestLLMGrounding:
    def _units(self):
        return [EvidenceUnit(evidence_id="ev_a", document_id="d", modality=Modality.TEXT, source_type="t",
                             text="Refresher training is required every 12 months.", extraction_method="t")]

    def test_unquoted_claims_are_dropped(self):
        payload = {"answerable": True, "claims": [
            {"text": "Refresher training is required every 12 months.", "evidence_id": "ev_a", "quote": "required every 12 months"},
            {"text": "Training costs 500 dollars.", "evidence_id": "ev_a", "quote": "costs 500 dollars"}]}
        p = LLMProvider(api_key="x", session=_FakeSession(payload))
        d = p.draft_answer("How often is refresher training required?", self._units())
        assert [c.text for c in d.claims] == ["Refresher training is required every 12 months."]
        assert "500" not in d.answer_text

    def test_not_answerable(self):
        p = LLMProvider(api_key="x", session=_FakeSession({"answerable": False, "claims": []}))
        assert p.draft_answer("Who is the CEO?", self._units()).claims == []

    def test_failure_falls_back_to_local_engine(self):
        p = LLMProvider(api_key="x", session=_FakeSession({}, status=429))
        d = p.draft_answer("How often is refresher training required?", self._units())
        assert d.claims and any(n.startswith("llm_fallback") for n in d.notes)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


class TestAPIAndGovernance:
    def _signup(self, c, name, pw="correct-horse-9"):
        r = c.post("/api/auth/signup", json={"username": name, "password": pw})
        assert r.status_code == 200, r.text
        return {"Authorization": f"Bearer {r.json()['token']}"}

    def test_short_password_rejected(self, client):
        assert client.post("/api/auth/signup", json={"username": "shorty", "password": "abc"}).status_code == 400

    def test_demo_disabled_by_default(self, client):
        assert client.post("/api/auth/demo").status_code == 404

    def test_unauthenticated_and_tampered_tokens(self, client):
        assert client.get("/api/documents").status_code == 401
        h = self._signup(client, "tamper_user")
        bad = {"Authorization": h["Authorization"][:-3] + "abc"}
        assert client.get("/api/documents", headers=bad).status_code == 401

    def test_full_flow_with_export_and_audit_chain(self, client):
        h = self._signup(client, "flow_user")
        pdf = fixture_path("01_Enterprise_Training_Policy.pdf").read_bytes()
        up = client.post("/api/upload", headers=h, files={"file": ("policy.pdf", pdf, "application/pdf")})
        assert up.status_code == 200 and up.json()["status"] == "ready"
        did = up.json()["document_id"]
        q = client.post("/api/query", headers=h, json={"query": "How often is refresher training required?", "document_ids": [did]})
        assert q.status_code == 200 and "12 months" in q.json()["answer_text"]
        trail = client.get(f"/api/audit/{q.json()['query_id']}", headers=h).json()
        assert trail[-1]["hash"] and trail[-1]["payload"]["claims"]
        csv_text = client.get("/api/history/export?format=csv", headers=h).text
        assert "audit_hash" in csv_text and "refresher" in csv_text.lower()
        assert client.get("/api/audit/verify", headers=h).json()["intact"] is True
        other = self._signup(client, "other_user")
        assert client.get(f"/api/documents/{did}", headers=other).status_code == 404
        d = client.delete(f"/api/documents/{did}?purge_history=true", headers=h).json()
        assert d["status"] == "permanently_deleted" and d["history_entries_purged"] >= 1

    def test_tampering_breaks_audit_chain(self, client):
        storage.audit_write("x", "q_tamper", "complete", {"answer": "original"})
        with storage._lock, storage._c() as c:
            c.execute("UPDATE audit_log SET payload=? WHERE query_id='q_tamper'", (json.dumps({"answer": "edited"}),))
        v = storage.audit_verify_chain()
        assert v["intact"] is False and v["reason"] == "entry content altered"
        with storage._lock, storage._c() as c:
            c.execute("DELETE FROM audit_log WHERE query_id='q_tamper'")

    def test_rate_limiter(self):
        dep = _limit("unit", 2)

        class Req:
            headers, client = {}, type("C", (), {"host": "1.2.3.4"})()
        dep(Req()); dep(Req())
        with pytest.raises(Exception) as e:
            dep(Req())
        assert "429" in str(e.value.status_code)

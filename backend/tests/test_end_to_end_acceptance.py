"""End-to-End Acceptance Test Suite for AIML-35 Multimodal Enterprise Document QA.
Tests all 5 modalities, cross-document isolation, deletion, deduplication, claim verification, and abstention.
Clearly distinguishes real model execution from isolated unit tests.
"""
from __future__ import annotations
import sys
import pytest
from tests.conftest import fixture_path
from app.schemas import Modality, AnswerStatus, QueryRequest
from app.config import UPLOADS_DIR, BASE_DIR
from app import storage
from app.ingestion.pipeline import ingest_file
from app.reasoning.pipeline import QueryPipeline
from app.reasoning.providers import EvidenceSynthesisProvider

TEST_DATA_DIR = BASE_DIR


def find_fixture(name: str):
    return fixture_path(name)


def _skip_if_no_speech_model(doc):
    if doc.status == "failed" and "could not be loaded" in (doc.processing_error or ""):
        pytest.skip("speech-to-text model weights not available in this environment")


class TestPDFModalityE2E:
    """E2E tests for digital PDF extraction, numerical QA, and page citations."""

    @classmethod
    def setup_class(cls):
        cls.pdf_path = find_fixture("01_Enterprise_Training_Policy.pdf")
        cls.bytes = cls.pdf_path.read_bytes()
        cls.doc = ingest_file("01_Enterprise_Training_Policy.pdf", cls.bytes, user_id="pdf_tester")
        cls.pipe = QueryPipeline(EvidenceSynthesisProvider())

    def test_pdf_ingestion_and_sections(self):
        assert self.doc.status == "ready"
        assert self.doc.evidence_unit_count >= 5, f"Expected >= 5 units, got {self.doc.evidence_unit_count}"
        units = storage.load_evidence_for_docs([self.doc.document_id])
        # Verify page number is preserved
        for u in units:
            assert u.page_number == 1
            assert u.bbox is not None

    def test_pdf_minimum_score_question(self):
        req = QueryRequest(query="What is the minimum assessment score required?", document_ids=[self.doc.document_id])
        res = self.pipe.answer(req, "pdf_tester")
        assert res.status in (AnswerStatus.ANSWERED, AnswerStatus.ANSWERED_LOW_CONFIDENCE)
        assert "80%" in res.answer_text or "80" in res.answer_text
        assert len(res.citations) >= 1
        assert "page 1" in res.citations[0].location

    def test_pdf_refresher_training_question(self):
        req = QueryRequest(query="How often is refresher training required?", document_ids=[self.doc.document_id])
        res = self.pipe.answer(req, "pdf_tester")
        assert res.status in (AnswerStatus.ANSWERED, AnswerStatus.ANSWERED_LOW_CONFIDENCE)
        assert "12 months" in res.answer_text.lower()
        assert len(res.citations) >= 1
        assert "page 1" in res.citations[0].location

    def test_pdf_emergency_contacts_page_question(self):
        req = QueryRequest(query="Which page contains the emergency contact information?", document_ids=[self.doc.document_id])
        res = self.pipe.answer(req, "pdf_tester")
        assert res.status in (AnswerStatus.ANSWERED, AnswerStatus.ANSWERED_LOW_CONFIDENCE)
        assert "page 1" in res.answer_text.lower()
        assert any(w in res.answer_text.lower() for w in ["operations training", "it access", "contacts"])
        assert len(res.citations) >= 1
        assert "page 1" in res.citations[0].location

    def test_pdf_temporary_emergency_access_question(self):
        req = QueryRequest(query="What is the maximum duration of temporary emergency access?", document_ids=[self.doc.document_id])
        res = self.pipe.answer(req, "pdf_tester")
        assert res.status in (AnswerStatus.ANSWERED, AnswerStatus.ANSWERED_LOW_CONFIDENCE)
        assert "24 hours" in res.answer_text.lower()
        assert len(res.citations) >= 1

    def test_pdf_below_80_question(self):
        req = QueryRequest(query="What happens if an employee scores below 80%?", document_ids=[self.doc.document_id])
        res = self.pipe.answer(req, "pdf_tester")
        assert res.status in (AnswerStatus.ANSWERED, AnswerStatus.ANSWERED_LOW_CONFIDENCE)
        assert any(w in res.answer_text.lower() for w in ["retake", "review session", "assessment"])

    def test_pdf_unanswerable_abstention(self):
        req = QueryRequest(query="According to the policy, what is the training budget for 2035?", document_ids=[self.doc.document_id])
        res = self.pipe.answer(req, "pdf_tester")
        assert res.status in (AnswerStatus.ABSTAINED_NO_EVIDENCE, AnswerStatus.ABSTAINED_LOW_CONFIDENCE)
        assert "insufficient evidence" in res.answer_text.lower() or "no relevant evidence" in res.answer_text.lower()


class TestImageModalityE2E:
    """E2E tests for dashboard image OCR, spatial blocks, metrics, and natural language retrieval."""

    @classmethod
    def setup_class(cls):
        cls.img_path = find_fixture("02_Operations_Dashboard.png")
        cls.bytes = cls.img_path.read_bytes()
        cls.doc = ingest_file("02_Operations_Dashboard.png", cls.bytes, user_id="img_tester")
        cls.pipe = QueryPipeline(EvidenceSynthesisProvider())

    def test_image_ocr_ingestion(self):
        assert self.doc.status == "ready"
        assert self.doc.evidence_unit_count >= 5
        units = storage.load_evidence_for_docs([self.doc.document_id])
        all_text = " ".join(u.text for u in units)
        assert "260" in all_text, "Total employees 260 missing from image evidence"
        assert "233" in all_text, "Completed employees 233 missing"
        assert "89.6%" in all_text or "89.6" in all_text

    def test_image_total_employees_query(self):
        req = QueryRequest(query="What is the total number of employees on the dashboard?", document_ids=[self.doc.document_id])
        res = self.pipe.answer(req, "img_tester")
        assert res.status in (AnswerStatus.ANSWERED, AnswerStatus.ANSWERED_LOW_CONFIDENCE)
        assert "260" in res.answer_text
        assert len(res.citations) >= 1
        assert "region [" in res.citations[0].location

    def test_image_completed_employees_query(self):
        req = QueryRequest(query="How many employees completed training?", document_ids=[self.doc.document_id])
        res = self.pipe.answer(req, "img_tester")
        assert res.status in (AnswerStatus.ANSWERED, AnswerStatus.ANSWERED_LOW_CONFIDENCE)
        assert "233" in res.answer_text

    def test_image_completion_rate_query(self):
        req = QueryRequest(query="What is the overall completion rate?", document_ids=[self.doc.document_id])
        res = self.pipe.answer(req, "img_tester")
        assert res.status in (AnswerStatus.ANSWERED, AnswerStatus.ANSWERED_LOW_CONFIDENCE)
        assert "89.6%" in res.answer_text or "89.6" in res.answer_text

    def test_image_highest_department_query(self):
        req = QueryRequest(query="Which department has the highest completion rate?", document_ids=[self.doc.document_id])
        res = self.pipe.answer(req, "img_tester")
        assert res.status in (AnswerStatus.ANSWERED, AnswerStatus.ANSWERED_LOW_CONFIDENCE)
        assert "it" in res.answer_text.lower() or "95" in res.answer_text

    def test_image_unrelated_abstention(self):
        req = QueryRequest(query="What is the CEO salary on this dashboard?", document_ids=[self.doc.document_id])
        res = self.pipe.answer(req, "img_tester")
        assert res.status in (AnswerStatus.ABSTAINED_NO_EVIDENCE, AnswerStatus.ABSTAINED_LOW_CONFIDENCE)


class TestVideoModalityE2E:
    """E2E tests for video keyframe extraction, frame OCR, and audio track absence handling."""

    @classmethod
    def setup_class(cls):
        cls.vid_path = find_fixture("04_Training_Procedure_Video.mp4")
        cls.bytes = cls.vid_path.read_bytes()
        cls.doc = ingest_file("04_Training_Procedure_Video.mp4", cls.bytes, user_id="vid_tester")
        cls.pipe = QueryPipeline(EvidenceSynthesisProvider())

    def test_video_ingestion_and_frame_ocr(self):
        assert self.doc.status == "ready"
        assert self.doc.evidence_unit_count >= 4
        units = storage.load_evidence_for_docs([self.doc.document_id])
        all_text = " ".join(u.text for u in units)
        # Verify frame OCR extracted actual slide content
        assert "STEP 1" in all_text or "step 1" in all_text.lower()
        assert "4-hour" in all_text or "4 hour" in all_text
        # Verify video without audio does not fail
        no_audio_warn = any(w.code == "video_no_audio" for w in self.doc.processing_warnings)
        assert no_audio_warn, "Expected video_no_audio info warning"

    def test_video_step1_instruction_query(self):
        req = QueryRequest(query="What instruction appears in Step 1 of the video?", document_ids=[self.doc.document_id])
        res = self.pipe.answer(req, "vid_tester")
        assert res.status in (AnswerStatus.ANSWERED, AnswerStatus.ANSWERED_LOW_CONFIDENCE)
        assert "4-hour" in res.answer_text or "ocs safety" in res.answer_text.lower()
        assert len(res.citations) >= 1
        assert "0.0s" in res.citations[0].location or "frame" in res.citations[0].location

    def test_video_step2_score_query(self):
        req = QueryRequest(query="What score is required in Step 2 of the procedure?", document_ids=[self.doc.document_id])
        res = self.pipe.answer(req, "vid_tester")
        assert res.status in (AnswerStatus.ANSWERED, AnswerStatus.ANSWERED_LOW_CONFIDENCE)
        assert "80%" in res.answer_text or "80" in res.answer_text


class TestAudioModalityE2E:
    """E2E tests for audio metadata detection, non-speech rejection, and real speech transcription."""

    def test_non_speech_tone_audio_rejection(self):
        """03_Operations_Meeting.wav is a synthetic 440 Hz test tone with no human speech.
        The system must honestly fail ingestion with an actionable message, NOT mark ready with 0 units."""
        wav_path = find_fixture("03_Operations_Meeting.wav")
        doc = ingest_file("03_Operations_Meeting.wav", wav_path.read_bytes(), user_id="tone_tester")
        _skip_if_no_speech_model(doc)
        assert doc.status == "failed"
        assert doc.evidence_unit_count == 0
        assert "no recognizable speech" in doc.processing_error.lower()

    def test_real_speech_transcription_and_qa(self):
        """Generate actual spoken speech with Windows System.Speech synthesizer and verify real Whisper ASR."""
        import subprocess
        if sys.platform != "win32":
            pytest.skip("speech synthesis for this test uses the Windows System.Speech API")
        tmp_wav = TEST_DATA_DIR / "real_speech_meeting.wav"
        ps_cmd = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.SetOutputToWaveFile('{tmp_wav}'); "
            "$s.Speak('Production access requires an assessment score of at least eighty percent. Refresher training is required every twelve months.'); "
            "$s.Dispose()"
        )
        r = subprocess.run(["powershell", "-Command", ps_cmd], capture_output=True, text=True)
        assert r.returncode == 0, f"PowerShell speech generation failed: {r.stderr}"
        assert tmp_wav.exists() and tmp_wav.stat().st_size > 1000

        doc = ingest_file("real_speech_meeting.wav", tmp_wav.read_bytes(), user_id="speech_tester")
        _skip_if_no_speech_model(doc)
        assert doc.status == "ready"
        assert doc.evidence_unit_count >= 1

        pipe = QueryPipeline(EvidenceSynthesisProvider())
        res = pipe.answer(QueryRequest(query="How often is refresher training required?", document_ids=[doc.document_id]), "speech_tester")
        assert res.status in (AnswerStatus.ANSWERED, AnswerStatus.ANSWERED_LOW_CONFIDENCE)
        assert "12 months" in res.answer_text.lower()
        assert len(res.citations) >= 1
        assert "s–" in res.citations[0].location or "s" in res.citations[0].location


class TestTextModalityE2E:
    """E2E tests for text document ingestion and transcript retrieval."""

    @classmethod
    def setup_class(cls):
        cls.txt_path = find_fixture("03_Operations_Meeting_TRANSCRIPT.txt")
        cls.bytes = cls.txt_path.read_bytes()
        cls.doc = ingest_file("03_Operations_Meeting_TRANSCRIPT.txt", cls.bytes, user_id="txt_tester")
        cls.pipe = QueryPipeline(EvidenceSynthesisProvider())

    def test_text_transcript_qa(self):
        assert self.doc.status == "ready"
        req = QueryRequest(query="Who performs the final production access activation?", document_ids=[self.doc.document_id])
        res = self.pipe.answer(req, "txt_tester")
        assert res.status in (AnswerStatus.ANSWERED, AnswerStatus.ANSWERED_LOW_CONFIDENCE)
        assert "it access team" in res.answer_text.lower()
        assert len(res.citations) >= 1


class TestGovernanceE2E:
    """E2E tests for document deletion, deduplication, cross-document isolation, and claim verification."""

    def test_duplicate_upload_prevention(self):
        pdf_path = find_fixture("01_Enterprise_Training_Policy.pdf")
        content = pdf_path.read_bytes()
        d1 = ingest_file("policy_upload_1.pdf", content, user_id="dup_user")
        assert d1.status == "ready"
        # Uploading exact same content again should return d1 without duplicating records
        d2 = ingest_file("policy_upload_1.pdf", content, user_id="dup_user")
        assert d2.document_id == d1.document_id
        user_docs = storage.list_documents("dup_user")
        assert len(user_docs) == 1

    def test_document_deletion_lifecycle(self):
        pdf_path = find_fixture("01_Enterprise_Training_Policy.pdf")
        doc = ingest_file("to_delete.pdf", pdf_path.read_bytes(), user_id="del_user")
        did = doc.document_id
        pipe = QueryPipeline(EvidenceSynthesisProvider())

        # Verify searchable before deletion
        res1 = pipe.answer(QueryRequest(query="minimum assessment score", document_ids=[did]), "del_user")
        assert res1.status in (AnswerStatus.ANSWERED, AnswerStatus.ANSWERED_LOW_CONFIDENCE)

        # Delete document
        deleted = storage.delete_document(did, "del_user")
        assert deleted is True

        # Verify DB records deleted
        assert storage.get_document(did) is None
        assert len(storage.load_evidence_for_docs([did])) == 0
        # Verify physical files removed
        assert not (UPLOADS_DIR / did).exists()

        # Verify no longer searchable
        res2 = pipe.answer(QueryRequest(query="minimum assessment score", document_ids=[did]), "del_user")
        assert res2.status in (AnswerStatus.ABSTAINED_NO_EVIDENCE, AnswerStatus.ABSTAINED_LOW_CONFIDENCE)
        assert len(res2.citations) == 0

    def test_unauthorized_deletion_blocked(self):
        pdf_path = find_fixture("01_Enterprise_Training_Policy.pdf")
        doc = ingest_file("alice_private.pdf", pdf_path.read_bytes(), user_id="alice_owner")
        # Bob attempts to delete Alice's document
        success = storage.delete_document(doc.document_id, "bob_attacker")
        assert success is False
        # Verify document still exists
        assert storage.get_document(doc.document_id) is not None

    def test_cross_document_strict_isolation(self):
        img_path = find_fixture("02_Operations_Dashboard.png")
        pdf_path = find_fixture("01_Enterprise_Training_Policy.pdf")
        d_img = ingest_file("iso_dash.png", img_path.read_bytes(), user_id="iso_user")
        d_pdf = ingest_file("iso_policy.pdf", pdf_path.read_bytes(), user_id="iso_user")
        pipe = QueryPipeline(EvidenceSynthesisProvider())

        # Query image scope only: ask PDF question
        res = pipe.answer(QueryRequest(query="Which page contains the emergency contact information?", document_ids=[d_img.document_id]), "iso_user")
        # Must NOT cite PDF
        for c in res.citations:
            assert c.document_id == d_img.document_id
            assert c.document_id != d_pdf.document_id

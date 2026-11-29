"""Comprehensive tests: all modalities, isolation, verification, gate, e2e."""
import os,sys,tempfile
import pytest
from app.schemas import *
from app.ingestion.detect import detect_modality,UnsupportedFileError
from app.ingestion.text_processor import TextProcessor
from app.ingestion.pdf_processor import PDFProcessor
from app.ingestion.image_processor import ImageProcessor
from app.indexing.retriever import ScopedRetriever
from app.verification.entailment import LexicalEntailmentScorer
from app.verification.confidence import decide
from app.reasoning.providers import EvidenceSynthesisProvider
from app.reasoning.pipeline import QueryPipeline
from app import storage

class TestDetection:
    def test_pdf(self): assert detect_modality("d.pdf",b"%PDF-1.4")==Modality.PDF
    def test_image(self): assert detect_modality("p.png",b"\x89PNG\r\n\x1a\n")==Modality.IMAGE
    def test_text(self): assert detect_modality("n.txt",b"Hi")==Modality.TEXT
    def test_audio(self): assert detect_modality("a.mp3",b"ID3xxx")==Modality.AUDIO
    def test_video(self): assert detect_modality("v.mp4",b"\x00\x00\x00\x18")==Modality.VIDEO
    def test_bad(self):
        with pytest.raises(UnsupportedFileError): detect_modality("f.xyz",b"x")

class TestTextProcessor:
    def test_sections(self):
        with tempfile.NamedTemporaryFile("w",suffix=".md",delete=False) as f:
            f.write("# Policy\n\nLeave is 18 days.\n\nSick leave is 10 days.\n");f.flush()
            r=TextProcessor().process(f.name,"doc1")
        assert len(r.evidence_units)==2
        assert r.evidence_units[0].section_path=="Policy"

class TestPDFProcessor:
    def test_digital(self):
        try: from reportlab.pdfgen import canvas
        except: pytest.skip("reportlab unavailable")
        with tempfile.NamedTemporaryFile(suffix=".pdf",delete=False) as f:
            c=canvas.Canvas(f.name)
            c.drawString(72,720,"The OCS Safety course duration is 4 hours.")
            c.drawString(72,700,"Total employees: 260. Pending: 27.")
            c.drawString(72,680,"Revenue for Q3 was 4.7 million USD.")
            c.save()
            r=PDFProcessor().process(f.name,"doc_pdf")
        assert len(r.evidence_units)>=1
        all_text=" ".join(u.text for u in r.evidence_units)
        assert "4 hours" in all_text
        assert "260" in all_text
        assert r.evidence_units[0].page_number==1
        assert r.evidence_units[0].bbox is not None

class TestImageSpatialGrouping:
    def test_label_value(self):
        from PIL import Image,ImageDraw
        with tempfile.NamedTemporaryFile(suffix=".png",delete=False) as f:
            img=Image.new("RGB",(600,400),"white");d=ImageDraw.Draw(img)
            d.text((50,50),"TOTAL EMPLOYEES",fill="black")
            d.text((50,80),"260",fill="black")
            d.text((50,200),"REVENUE",fill="black")
            d.text((50,230),"4.7 MILLION",fill="black")
            img.save(f.name)
            r=ImageProcessor().process(f.name,"doc_img")
        blocks=[u for u in r.evidence_units if u.source_type=="image_ocr_block"]
        all_text=" ".join(u.text for u in blocks)
        assert "260" in all_text,"Value missing from spatial blocks"
        full=[u for u in r.evidence_units if u.source_type=="image_full_ocr"]
        assert len(full)>=1 and "260" in full[0].text

class TestScopedRetrieval:
    def test_isolation(self):
        storage.init_db()
        storage.save_evidence([
            EvidenceUnit(document_id="doc_A",modality=Modality.PDF,source_type="pdf_text_block",
                text="The minimum assessment score required is 75 percent.",extraction_method="t"),
            EvidenceUnit(document_id="doc_B",modality=Modality.IMAGE,source_type="image_ocr_block",
                text="Operations Dashboard Q3 2024 Reporting Period July to September",extraction_method="t")])
        r=ScopedRetriever()
        hits=r.search("reporting period",document_ids=["doc_B"],top_k=5)
        assert len(hits)>=1
        for u,_ in hits: assert u.document_id=="doc_B"
        hits=r.search("assessment score",document_ids=["doc_A"],top_k=5)
        assert len(hits)>=1
        for u,_ in hits: assert u.document_id=="doc_A"

class TestEntailment:
    def setup_method(self): self.s=LexicalEntailmentScorer()
    def test_supported(self):
        r=self.s.score_claim("Leave is 18 days.","Annual leave is 18 days per year.")
        assert r.label=="entailed" and r.score>0.4
    def test_fabricated_number(self):
        r=self.s.score_claim("Leave is 45 days.","Annual leave is 18 days per year.")
        assert r.label=="not_entailed" and r.score<0.3
    def test_label_only_penalty(self):
        r=self.s.score_claim("Total employees","TOTAL EMPLOYEES",query="total employees")
        assert r.score<0.7
    def test_label_with_value(self):
        r=self.s.score_claim("Total employees is 260","TOTAL EMPLOYEES 260",query="total employees")
        assert r.label in ("entailed","partially_entailed")
    def test_cap_below_1(self):
        r=self.s.score_claim("exact words","exact words")
        assert r.score<=0.85

class TestGate:
    def test_no_evidence(self): assert decide([],0).status==AnswerStatus.ABSTAINED_NO_EVIDENCE
    def test_supported(self):
        v=[ClaimVerdict(claim_text="x",cited_evidence_ids=["a"],entailment_label="entailed",entailment_score=0.7)]
        assert decide(v,3).status==AnswerStatus.ANSWERED
    def test_unsupported(self):
        v=[ClaimVerdict(claim_text="x",cited_evidence_ids=["a"],entailment_label="not_entailed",entailment_score=0.1)]
        assert decide(v,3).status==AnswerStatus.ABSTAINED_LOW_CONFIDENCE
    def test_conflicting(self):
        v=[ClaimVerdict(claim_text="a",cited_evidence_ids=["x"],entailment_label="entailed",entailment_score=0.9),
           ClaimVerdict(claim_text="b",cited_evidence_ids=["y"],entailment_label="not_entailed",entailment_score=0.1)]
        assert decide(v,5).status==AnswerStatus.ABSTAINED_CONFLICTING

class TestCrossDocIsolation:
    def test_image_vs_pdf(self):
        storage.init_db()
        for did,fn,mod in [("pdf_loans","loans.pdf",Modality.PDF),("img_dash","dash.png",Modality.IMAGE)]:
            storage.save_document(DocumentRecord(document_id=did,filename=fn,modality=mod,mime_type="x",
                size_bytes=1,sha256=did,user_id="tester",status="ready",evidence_unit_count=2))
        storage.save_evidence([
            EvidenceUnit(document_id="pdf_loans",modality=Modality.PDF,source_type="pdf_text_block",
                text="Minimum assessment score required is 75 percent.",extraction_method="t"),
            EvidenceUnit(document_id="img_dash",modality=Modality.IMAGE,source_type="image_ocr_block",
                text="Operations Dashboard Q3 2024 Reporting Period July September",extraction_method="t"),
            EvidenceUnit(document_id="img_dash",modality=Modality.IMAGE,source_type="image_ocr_block",
                text="Training completion rate 89.6 percent Total Employees 260",extraction_method="t")])
        pipe=QueryPipeline(EvidenceSynthesisProvider())
        r1=pipe.answer(QueryRequest(query="What is the reporting period?",document_ids=["img_dash"]),user_id="tester")
        for c in r1.citations: assert c.document_id=="img_dash",f"BUG: cited {c.document_id}"
        r2=pipe.answer(QueryRequest(query="minimum assessment score",document_ids=["pdf_loans"]),user_id="tester")
        for c in r2.citations: assert c.document_id=="pdf_loans"

    def test_user_isolation(self):
        storage.init_db()
        storage.save_document(DocumentRecord(document_id="d_a",filename="a.pdf",modality=Modality.PDF,
            mime_type="x",size_bytes=1,sha256="a1",user_id="alice",status="ready",evidence_unit_count=1))
        storage.save_evidence([EvidenceUnit(document_id="d_a",modality=Modality.PDF,source_type="t",
            text="Alice secret salary 100000",extraction_method="t")])
        storage.save_document(DocumentRecord(document_id="d_b",filename="b.png",modality=Modality.IMAGE,
            mime_type="x",size_bytes=1,sha256="b1",user_id="bob",status="ready",evidence_unit_count=1))
        storage.save_evidence([EvidenceUnit(document_id="d_b",modality=Modality.IMAGE,source_type="t",
            text="Dashboard revenue 5M",extraction_method="t")])
        pipe=QueryPipeline(EvidenceSynthesisProvider())
        r=pipe.answer(QueryRequest(query="salary"),user_id="bob")
        for c in r.citations: assert c.document_id!="d_a","USER ISOLATION BUG"

class TestDashboardValue:
    def test_260_in_answer(self):
        storage.init_db()
        storage.save_document(DocumentRecord(document_id="dash1",filename="dashboard.png",
            modality=Modality.IMAGE,mime_type="image/png",size_bytes=1,sha256="d1",
            user_id="tester",status="ready",evidence_unit_count=2))
        storage.save_evidence([
            EvidenceUnit(document_id="dash1",modality=Modality.IMAGE,source_type="image_ocr_block",
                text="TOTAL EMPLOYEES 260",extraction_method="tesseract.spatial_blocks"),
            EvidenceUnit(document_id="dash1",modality=Modality.IMAGE,source_type="image_full_ocr",
                text="TOTAL EMPLOYEES 260 REVENUE 4.7 MILLION",extraction_method="tesseract.full_page")])
        pipe=QueryPipeline(EvidenceSynthesisProvider())
        r=pipe.answer(QueryRequest(query="total number of employees",document_ids=["dash1"]),user_id="tester")
        assert "260" in r.answer_text,f"Missing value: {r.answer_text}"
        assert r.overall_confidence<1.0

class TestAbstention:
    def test_unrelated_question(self):
        storage.init_db()
        storage.save_document(DocumentRecord(document_id="d_leave",filename="leave.txt",modality=Modality.TEXT,
            mime_type="text/plain",size_bytes=1,sha256="lv",user_id="tester",status="ready",evidence_unit_count=1))
        storage.save_evidence([EvidenceUnit(document_id="d_leave",modality=Modality.TEXT,source_type="text_chunk",
            text="Employees are entitled to 18 days of paid annual leave.",extraction_method="t")])
        pipe=QueryPipeline(EvidenceSynthesisProvider())
        r=pipe.answer(QueryRequest(query="What is the CEO phone number?",document_ids=["d_leave"]),user_id="tester")
        # Should have low confidence since evidence is about leave, not phone numbers
        assert r.overall_confidence < 0.8 or "abstain" in r.status.value.lower() or r.retrieved_evidence_count == 0

class TestAudioEvidence:
    """Tests that audio evidence units are properly structured (uses synthetic data)."""
    def test_audio_evidence_structure(self):
        storage.init_db()
        # Simulate what AudioProcessor would produce
        storage.save_document(DocumentRecord(document_id="aud1",filename="meeting.wav",modality=Modality.AUDIO,
            mime_type="audio/wav",size_bytes=1000,sha256="au1",user_id="tester",status="ready",evidence_unit_count=3))
        storage.save_evidence([
            EvidenceUnit(document_id="aud1",modality=Modality.AUDIO,source_type="audio_segment",
                text="The quarterly revenue was 4.7 million dollars.",
                timestamp_start_ms=5000,timestamp_end_ms=12000,extraction_method="faster_whisper.base"),
            EvidenceUnit(document_id="aud1",modality=Modality.AUDIO,source_type="audio_segment",
                text="We need to increase hiring by 15 percent next quarter.",
                timestamp_start_ms=15000,timestamp_end_ms=22000,extraction_method="faster_whisper.base"),
            EvidenceUnit(document_id="aud1",modality=Modality.AUDIO,source_type="audio_full_transcript",
                text="The quarterly revenue was 4.7 million dollars. We need to increase hiring by 15 percent next quarter.",
                timestamp_start_ms=5000,timestamp_end_ms=22000,
                extraction_method="faster_whisper.base.full")])
        pipe=QueryPipeline(EvidenceSynthesisProvider())
        r=pipe.answer(QueryRequest(query="What was the quarterly revenue?",document_ids=["aud1"]),user_id="tester")
        assert "4.7" in r.answer_text or "million" in r.answer_text.lower()
        # Citation should show timestamp
        for c in r.citations:
            assert c.modality=="audio"
            assert "s–" in c.location or "s" in c.location  # has timestamp

class TestVideoEvidence:
    """Tests video evidence retrieval (uses synthetic data)."""
    def test_video_evidence(self):
        storage.init_db()
        storage.save_document(DocumentRecord(document_id="vid1",filename="training.mp4",modality=Modality.VIDEO,
            mime_type="video/mp4",size_bytes=5000,sha256="vi1",user_id="tester",status="ready",evidence_unit_count=3))
        storage.save_evidence([
            EvidenceUnit(document_id="vid1",modality=Modality.VIDEO,source_type="video_keyframe",
                text="[keyframe 0.0s frame 0 640x480px]",timestamp_start_ms=0,frame_number=0,
                bbox=BoundingBox(x0=0,y0=0,x1=640,y1=480),extraction_method="opencv"),
            EvidenceUnit(document_id="vid1",modality=Modality.VIDEO,source_type="video_audio_segment",
                text="Welcome to the safety training module. Today we will cover emergency procedures.",
                timestamp_start_ms=1000,timestamp_end_ms=8000,extraction_method="faster_whisper.base"),
            EvidenceUnit(document_id="vid1",modality=Modality.VIDEO,source_type="video_audio_segment",
                text="Step one is to locate the nearest exit. Step two is to alert your supervisor.",
                timestamp_start_ms=10000,timestamp_end_ms=18000,extraction_method="faster_whisper.base")])
        pipe=QueryPipeline(EvidenceSynthesisProvider())
        r=pipe.answer(QueryRequest(query="What are the steps in the training?",document_ids=["vid1"]),user_id="tester")
        assert any(w in r.answer_text.lower() for w in ["step","exit","supervisor","emergency"])
        for c in r.citations:
            assert c.modality=="video"

if __name__=="__main__": pytest.main([__file__,"-v"])

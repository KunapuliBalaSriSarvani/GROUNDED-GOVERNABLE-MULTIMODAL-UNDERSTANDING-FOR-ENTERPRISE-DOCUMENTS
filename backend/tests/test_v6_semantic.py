"""Semantic layer: wiring, rank fusion, NLI veto, AI-description cap and graceful fallback (fake models), plus a
real-model smoke test that runs only where scripts/fetch_models.py has been run (CI does this)."""
import numpy as np
import pytest
from app import semantic, storage
from app.reasoning.pipeline import QueryPipeline
from app.reasoning.providers import EvidenceSynthesisProvider
from app.reasoning.text_utils import stems
from app.schemas import AnswerStatus, DocumentRecord, EvidenceUnit, Modality, QueryRequest


class FakeEmbedder:
    """Bag-of-stems hashing vectors, plus one planted paraphrase pair to prove fusion adds dense-only hits."""
    name = "fake-embed"

    def embed(self, texts, query=False):
        out = []
        for t in texts:
            v = np.zeros(64, np.float32)
            for s in stems(t.replace("badge", "credential")):
                v[hash(s) % 64] += 1
            out.append(v / max(np.linalg.norm(v), 1e-9))
        return np.vstack(out)


class FakeNLI:
    name = "fake-nli"

    def __init__(self, contradict=False):
        self.contradict = contradict

    def score(self, premise, hypothesis):
        return ({"entailment": 0.05, "contradiction": 0.9, "neutral": 0.05} if self.contradict else
                {"entailment": 0.95, "contradiction": 0.01, "neutral": 0.04})


def _doc(user, units_text, source="txt_paragraph", modality=Modality.TEXT):
    d = DocumentRecord(filename="policy.txt", modality=modality, mime_type="text/plain", size_bytes=1,
                       sha256=f"sha_{user}_{len(units_text)}", user_id=user, status="ready")
    units = [EvidenceUnit(document_id=d.document_id, modality=modality, source_type=source, text=t,
                          extraction_method="test") for t in units_text]
    d.evidence_unit_count = len(units)
    storage.save_document(d)
    storage.save_evidence(units)
    return d, units


@pytest.fixture
def pipe():
    return QueryPipeline(EvidenceSynthesisProvider())


def test_install_reports_status(pipe, monkeypatch):
    monkeypatch.setattr(semantic, "MODE", "auto")
    st = semantic.install(pipe, embedder=FakeEmbedder(), nli=FakeNLI())
    assert st["dense_retrieval"] == "fake-embed" and st["nli"] == "fake-nli"
    from app.ingestion import pipeline as ingestion
    ingestion.POST_PROCESSORS[:] = [h for h in ingestion.POST_PROCESSORS if h != pipe.dense.on_ingest]


def test_off_mode_loads_nothing(pipe, monkeypatch):
    monkeypatch.setattr(semantic, "MODE", "off")
    st = semantic.install(pipe)
    assert st["dense_retrieval"] is None and pipe.dense is None and pipe.nli is None


def test_missing_model_folder_is_not_an_error(pipe, monkeypatch, tmp_path):
    monkeypatch.setattr(semantic, "MODE", "on")
    monkeypatch.setattr(semantic, "MODEL_DIR", tmp_path)
    assert semantic.install(pipe)["dense_retrieval"] is None


def test_rank_fusion_adds_dense_hits():
    d, units = _doc("u_fuse", ["Staff must renew their credential every year.", "The cafeteria opens at 8 am."])
    idx = semantic.DenseIndex(FakeEmbedder())
    fused = idx.fuse("When must staff renew the badge?", [], units)
    assert fused and fused[0].evidence_id == units[0].evidence_id
    assert storage.load_embeddings([d.document_id], "fake-embed"), "vectors are cached in SQLite"


def test_nli_contradiction_vetoes_claim(pipe):
    d, _ = _doc("u_nli", ["Refresher training is required every 12 months."])
    pipe.nli = FakeNLI(contradict=True)
    r = pipe.answer(QueryRequest(query="How often is refresher training required?"), "u_nli")
    assert r.status != AnswerStatus.ANSWERED
    assert r.claim_verdicts[0].nli_contradiction == 0.9


def test_nli_support_is_recorded(pipe):
    _doc("u_nli2", ["Refresher training is required every 12 months."])
    pipe.nli = FakeNLI()
    r = pipe.answer(QueryRequest(query="How often is refresher training required?"), "u_nli2")
    assert r.status == AnswerStatus.ANSWERED and r.claim_verdicts[0].nli_entailment == 0.95


def test_ai_description_never_counts_as_verified(pipe):
    _doc("u_ai", ["AI-generated description: Bar chart. Revenue rose from 2.1 to 3.4 crore between Q1 and Q4."],
         source=semantic.AI_SOURCE, modality=Modality.IMAGE)
    r = pipe.answer(QueryRequest(query="How did revenue change between Q1 and Q4?"), "u_ai")
    assert r.status in (AnswerStatus.ANSWERED_LOW_CONFIDENCE, AnswerStatus.ABSTAINED_LOW_CONFIDENCE,
                        AnswerStatus.ABSTAINED_NO_EVIDENCE)
    if r.claim_verdicts:
        assert r.claim_verdicts[0].ai_generated_source and r.claim_verdicts[0].entailment_score <= semantic.AI_CAP


def test_vision_hook_marks_evidence(monkeypatch, tmp_path):
    monkeypatch.setattr(semantic, "describe_image", lambda p: "A line chart titled Sales with values 10 and 20.")
    d = DocumentRecord(filename="c.png", modality=Modality.IMAGE, mime_type="image/png", size_bytes=1, sha256="v",
                       user_id="u_vis", status="ready")
    storage.save_document(d)
    units = []
    semantic.vision_hook(d, units)
    assert units and units[0].source_type == semantic.AI_SOURCE and units[0].text.startswith("AI-generated description:")
    assert units[0].warnings[0].code == "ai_generated"


def test_dense_failure_falls_back(pipe):
    _doc("u_fail", ["Refresher training is required every 12 months."])

    class Broken:
        def fuse(self, *a, **k):
            raise RuntimeError("model crashed")
    pipe.dense = Broken()
    r = pipe.answer(QueryRequest(query="How often is refresher training required?"), "u_fail")
    assert r.status == AnswerStatus.ANSWERED


@pytest.mark.skipif(not (semantic.MODEL_DIR / semantic.EMBED_ID).exists(), reason="models not fetched")
def test_real_models_smoke():
    emb = semantic.Embedder(semantic.MODEL_DIR / semantic.EMBED_ID)
    v = emb.embed(["The refresher interval is twelve months.", "Parking is free for visitors."])
    q = emb.embed(["How often is refresher training?"], query=True)[0]
    assert v.shape[1] == 384 and float(q @ v[0]) > float(q @ v[1])
    nli = semantic.NLI(semantic.MODEL_DIR / semantic.NLI_ID)
    yes = nli.score("Refresher training is required every 12 months.", "Training must be refreshed yearly.")
    no = nli.score("Refresher training is required every 12 months.", "Refresher training is never required.")
    assert no["contradiction"] > yes["contradiction"]

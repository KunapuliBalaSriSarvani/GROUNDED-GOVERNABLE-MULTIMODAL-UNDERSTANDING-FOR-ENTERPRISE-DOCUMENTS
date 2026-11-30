"""Optional semantic layer. Each part is independent, off unless its model is present, and fails safe.

1. Dense retrieval  - BGE-small-en-v1.5 (ONNX, CPU). Query/passage cosine similarity is fused with the lexical
                       BM25+TF-IDF ranking by reciprocal rank fusion, so paraphrased questions find their passage.
2. NLI check        - DeBERTa-v3-xsmall MNLI (ONNX, CPU). For every claim: P(entail), P(contradict) against the
                       cited evidence. A contradiction vetoes the claim; the claim score blends lexical and NLI.
3. Image description - a vision model (OpenAI-compatible API, e.g. Gemini free tier) describes charts and photos.
                       Stored as evidence marked AI-generated; claims resting only on it are capped below the
                       answer threshold, so they are shown as low-confidence, never as verified fact.

Settings: MMQA_SEMANTIC=auto|on|off (auto: use the models found in MMQA_MODEL_DIR), MMQA_VISION=on|off.
Fetch the models once with `python scripts/fetch_models.py` (the Docker image does this at build time).
"""
from __future__ import annotations
import base64, logging, os
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import numpy as np
from app import storage
from app.schemas import EvidenceUnit, Modality, ProcessingWarning

logger = logging.getLogger(__name__)

MODE = os.environ.get("MMQA_SEMANTIC", "auto").lower()
MODEL_DIR = Path(os.environ.get("MMQA_MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))
EMBED_ID = "bge-small-en-v1.5"
NLI_ID = "nli-deberta-v3-xsmall"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
AI_SOURCE = "image_ai_description"
AI_CAP = 0.5            # below the 0.55 answer threshold: AI-described content is never released as verified fact
RRF_K = 50


# ----------------------------------------------------------------------------- ONNX models
class OnnxEncoder:
    """Tokenizer + ONNX session; loads tokenizer.json, config.json and onnx/model_quantized.onnx from one folder."""

    def __init__(self, folder: Path, max_len: int = 256):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        onnx = next((p for p in (folder / "onnx" / "model_quantized.onnx", folder / "model_quantized.onnx",
                                 folder / "onnx" / "model.onnx", folder / "model.onnx") if p.exists()), None)
        if onnx is None:
            raise FileNotFoundError(f"no ONNX model in {folder}")
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.enable_truncation(max_len)
        self.tok.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(os.environ.get("MMQA_ONNX_THREADS", "2")))
        self.sess = ort.InferenceSession(str(onnx), opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def run(self, texts, pairs=None):
        enc = self.tok.encode_batch(list(zip(texts, pairs)) if pairs else list(texts))
        feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
        return self.sess.run(None, feed)[0], feed["attention_mask"]


class Embedder:
    name = EMBED_ID

    def __init__(self, folder: Path):
        self.enc = OnnxEncoder(folder)

    def embed(self, texts: Sequence[str], query: bool = False, batch: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch):
            chunk = [(QUERY_PREFIX + t) if query else t for t in texts[i:i + batch]]
            hidden, _ = self.enc.run(chunk)
            v = hidden[:, 0, :]                                     # BGE: CLS token
            out.append(v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None))
        return np.vstack(out).astype(np.float32) if out else np.zeros((0, 384), np.float32)


class NLI:
    name = NLI_ID

    def __init__(self, folder: Path):
        import json
        self.enc = OnnxEncoder(folder, max_len=320)
        labels = json.loads((folder / "config.json").read_text(encoding="utf-8"))["id2label"]
        self.idx = {v.lower(): int(k) for k, v in labels.items()}

    def score(self, premise: str, hypothesis: str) -> Dict[str, float]:
        logits, _ = self.enc.run([premise[:2000]], [hypothesis[:500]])
        p = np.exp(logits[0] - logits[0].max())
        p = p / p.sum()
        return {"entailment": float(p[self.idx["entailment"]]), "contradiction": float(p[self.idx["contradiction"]]),
                "neutral": float(p[self.idx.get("neutral", 1)])}


# ----------------------------------------------------------------------------- dense retrieval
class DenseIndex:
    def __init__(self, embedder):
        self.embedder = embedder

    def _vectors(self, units: List[EvidenceUnit]) -> Dict[str, np.ndarray]:
        doc_ids = sorted({u.document_id for u in units})
        stored = storage.load_embeddings(doc_ids, self.embedder.name)
        vecs = {k: np.frombuffer(v, dtype=np.float32) for k, v in stored.items()}
        todo = [u for u in units if u.evidence_id not in vecs and u.text.strip()]
        if todo:   # documents ingested before the model was installed are embedded on first use
            m = self.embedder.embed([u.text for u in todo])
            storage.save_embeddings([(u.evidence_id, u.document_id, self.embedder.name, m[i].tobytes())
                                     for i, u in enumerate(todo)])
            vecs.update({u.evidence_id: m[i] for i, u in enumerate(todo)})
        return vecs

    def fuse(self, question: str, lexical: List[EvidenceUnit], scope_units: List[EvidenceUnit],
             top_k: int = 15) -> List[EvidenceUnit]:
        units = [u for u in scope_units if u.source_type != "image_whole"]
        if not units:
            return lexical
        vecs = self._vectors(units)
        q = self.embedder.embed([question], query=True)[0]
        sims = sorted(((float(np.dot(q, vecs[u.evidence_id])), u) for u in units if u.evidence_id in vecs),
                      key=lambda x: -x[0])[:top_k]
        score: Dict[str, float] = {}
        by_id = {u.evidence_id: u for u in units}
        for rank, u in enumerate(lexical):
            score[u.evidence_id] = score.get(u.evidence_id, 0) + 1 / (RRF_K + rank + 1)
            by_id[u.evidence_id] = u
        for rank, (s, u) in enumerate(sims):
            if s > 0.35:
                score[u.evidence_id] = score.get(u.evidence_id, 0) + 1 / (RRF_K + rank + 1)
        return [by_id[e] for e, _ in sorted(score.items(), key=lambda x: -x[1])][:max(top_k, len(lexical))]

    def on_ingest(self, doc, units: List[EvidenceUnit]):
        usable = [u for u in units if u.source_type != "image_whole" and u.text.strip()]
        if usable:
            m = self.embedder.embed([u.text for u in usable])
            storage.save_embeddings([(u.evidence_id, u.document_id, self.embedder.name, m[i].tobytes())
                                     for i, u in enumerate(usable)])


# ----------------------------------------------------------------------------- image descriptions (VLM)
VISION_PROMPT = ("Describe this business image factually for a search index: its type (chart, table, form, "
                 "photo, diagram), title, every label and number you can read, and what any chart shows "
                 "(trend direction, highest and lowest items). Do not guess anything you cannot see. Plain text, "
                 "at most 150 words.")


def describe_image(path: str, session=None) -> Optional[str]:
    import requests
    key = os.environ.get("LLM_API_KEY", "")
    if not key:
        return None
    base = (os.environ.get("LLM_BASE_URL") or "https://generativelanguage.googleapis.com/v1beta/openai/").rstrip("/")
    model = os.environ.get("VISION_MODEL") or os.environ.get("LLM_MODEL", "gemini-flash-latest")
    data = Path(path).read_bytes()
    if len(data) > 8 * 1024 * 1024:
        return None
    ext = Path(path).suffix.lower().lstrip(".") or "png"
    mime = {"jpg": "jpeg"}.get(ext, ext)
    body = {"model": model, "temperature": 0, "messages": [{"role": "user", "content": [
        {"type": "text", "text": VISION_PROMPT},
        {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{base64.b64encode(data).decode()}"}}]}]}
    r = (session or requests).post(f"{base}/chat/completions", json=body, timeout=45,
                                   headers={"Authorization": f"Bearer {key}"})
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"].strip()
    return text[:2000] or None


def vision_hook(doc, units: List[EvidenceUnit]):
    if doc.modality != Modality.IMAGE:
        return
    from app.config import UPLOADS_DIR
    desc = describe_image(str(UPLOADS_DIR / doc.document_id / doc.filename))
    if desc:
        u = EvidenceUnit(document_id=doc.document_id, modality=Modality.IMAGE, source_type=AI_SOURCE,
                         text=f"AI-generated description: {desc}", extraction_method="vlm:"
                         + (os.environ.get("VISION_MODEL") or os.environ.get("LLM_MODEL", "gemini-flash-latest")),
                         extraction_confidence=AI_CAP,
                         warnings=[ProcessingWarning(code="ai_generated", severity="info",
                                                     message="Written by a vision model; not text read from the file.")])
        storage.save_evidence([u])
        units.append(u)
        doc.evidence_unit_count = len(units)


# ----------------------------------------------------------------------------- wiring
def _load(cls, name):
    folder = MODEL_DIR / name
    if not folder.exists():
        return None
    try:
        return cls(folder)
    except Exception as e:
        logger.warning("semantic model %s not loaded: %s", name, e)
        return None


def install(pipeline, embedder=None, nli=None):
    """Attach whatever is available to the query pipeline and the ingestion hooks; report it in /api/health."""
    from app.ingestion import pipeline as ingestion
    status = {"mode": MODE, "dense_retrieval": None, "nli": None, "vision": None}
    if MODE != "off":
        embedder = embedder or _load(Embedder, EMBED_ID)
        nli = nli or _load(NLI, NLI_ID)
    else:
        embedder = nli = None
    if MODE == "on" and not (embedder and nli):
        logger.warning("MMQA_SEMANTIC=on but models are missing in %s; run scripts/fetch_models.py", MODEL_DIR)
    pipeline.dense = DenseIndex(embedder) if embedder else None
    pipeline.nli = nli
    if pipeline.dense:
        status["dense_retrieval"] = embedder.name
        if pipeline.dense.on_ingest not in ingestion.POST_PROCESSORS:
            ingestion.POST_PROCESSORS.append(pipeline.dense.on_ingest)
    if nli:
        status["nli"] = nli.name
    if os.environ.get("MMQA_VISION", "off").lower() == "on" and os.environ.get("LLM_API_KEY"):
        if vision_hook not in ingestion.POST_PROCESSORS:
            ingestion.POST_PROCESSORS.insert(0, vision_hook)
        status["vision"] = os.environ.get("VISION_MODEL") or os.environ.get("LLM_MODEL", "gemini-flash-latest")
    pipeline.semantic_status = status
    logger.info("semantic layer: %s", status)
    return status

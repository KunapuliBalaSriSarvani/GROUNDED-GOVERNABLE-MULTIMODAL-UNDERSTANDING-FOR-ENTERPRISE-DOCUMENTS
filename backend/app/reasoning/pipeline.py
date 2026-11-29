"""Query pipeline: scope -> intent -> retrieval -> grounded drafting -> claim verification -> relevance -> gate -> audit.

Every released sentence is a claim that (1) cites evidence from the user's own selected documents,
(2) is lexically entailed by that evidence, and (3) addresses the question asked.
"""
from __future__ import annotations
import logging, time
from typing import Dict, List, Tuple
from app import storage
from app.indexing.retriever import ScopedRetriever
from app.indexing.index_cache import scope_index
from app.reasoning import intents as I
from app.reasoning.base import DraftAnswer, DraftClaim, ReasoningProvider
from app.reasoning.extractive import EvidenceSynthesisProvider
from app.reasoning.text_utils import NUMBER, contains_fuzzy, stems, tokens
from app.schemas import QuestionPart, AnswerResult, AnswerStatus, Citation, ClaimVerdict, EvidenceUnit, QueryRequest
from app.verification.confidence import decide
from app.verification.entailment import LexicalEntailmentScorer
from app.verification.relevance import RELEVANCE_MIN, absent_terms, out_of_scope, relevance

logger = logging.getLogger(__name__)

COMPUTED = {"superlative", "region", "document", "table"}
AI_SOURCE, AI_CAP = "image_ai_description", 0.5     # see app.semantic
LOCATION_WORDS = ("page", "region", "timestamp", "frame", "located")


class QueryPipeline:
    def __init__(self, provider: ReasoningProvider):
        self.retriever = ScopedRetriever()
        self.provider = provider
        self.local = provider if isinstance(provider, EvidenceSynthesisProvider) else EvidenceSynthesisProvider()
        self.scorer = LexicalEntailmentScorer()
        self.dense = None          # app.semantic.DenseIndex when installed
        self.nli = None            # app.semantic.NLI when installed
        self.semantic_status = {"mode": "off", "dense_retrieval": None, "nli": None, "vision": None}

    # ------------------------------------------------------------------ entry point
    def answer(self, req: QueryRequest, user_id: str) -> AnswerResult:
        t0 = time.time()
        intent = I.classify(req.query)
        result = AnswerResult(query=req.query, status=AnswerStatus.ABSTAINED_NO_EVIDENCE, answer_text="",
                              provider_used=self.provider.name, intent=intent.kind)

        if req.document_ids:
            candidates = [storage.get_document(did) for did in req.document_ids]
        elif req.workspace_id:
            candidates = storage.workspace_documents(req.workspace_id)
        else:
            candidates = storage.list_documents(user_id)
        docs = {}
        for d in candidates:
            # Access is re-checked per document: a document id from another workspace is silently dropped.
            if d and d.status == "ready" and storage.can_read(user_id, d) and \
                    (not req.workspace_id or d.workspace_id == req.workspace_id):
                docs[d.document_id] = d
        result.workspace_id = req.workspace_id
        result.scoped_document_ids = list(docs)
        if not docs:
            result.answer_text = "No documents available in selected search scope. Please upload or select ready documents."
            return self._finish(result, t0, user_id, "no_scope")

        scope = self._narrow_by_hints(intent, docs, req.query)
        filenames = {did: docs[did].filename for did in docs}

        if intent.kind in (I.DOCUMENT_TEXT, I.SUMMARY):
            return self._document(req, intent, scope, filenames, result, t0, user_id)

        drafts: List[Tuple[str, DraftAnswer]] = []
        evidence: Dict[str, EvidenceUnit] = {}

        notes: List[str] = []
        questions = I.split_questions(req.query)
        skipped: Dict[str, str] = {}
        for sq in questions:
            it = I.classify(sq)
            # File-name and format hints are read per question: in "When is X? Which team has Y?" a word that
            # matches one file name must not hide the other documents from the second question.
            sq_scope = self._narrow_by_hints(it, docs, sq) if len(questions) > 1 else scope
            sidx = scope_index(sq_scope)          # cached per document; rebuilt only when evidence changes
            scope_units, vocabulary = sidx.units, sidx.vocab
            if it.kind in (I.QA, I.PAGE_LOCATION) and out_of_scope(sq, vocabulary):
                missing = absent_terms(sq, vocabulary)
                notes.append(f"out_of_scope: {', '.join(missing)}")
                skipped[sq] = f"The selected documents do not mention {', '.join(missing) or 'this'}."
                continue
            if it.kind in (I.SUPERLATIVE, I.REGION):
                ev = scope_units
            else:
                ev = [u for u, _ in self.retriever.search(sq, document_ids=sq_scope, top_k=max(req.top_k, 15))]
                if self.dense is not None:
                    try:
                        ev = self.dense.fuse(sq, ev, scope_units, top_k=max(req.top_k, 15))
                    except Exception as e:
                        logger.warning("dense retrieval skipped: %s", e)
                        notes.append(f"dense_retrieval_error: {type(e).__name__}")
                ev = self._with_neighbours(ev, scope_units)
            if not ev:
                skipped[sq] = "No passage in the selected documents matches this question."
                continue
            evidence.update({u.evidence_id: u for u in ev})
            try:
                draft = self.provider.draft_answer(sq, ev, it, filenames)
            except Exception as e:
                logger.exception("Reasoning provider error")
                draft = self.local.draft_answer(sq, ev, it, filenames)
                draft.notes.append(f"provider_error: {type(e).__name__}")
            for c in draft.claims:
                c.question = sq
            drafts.append((sq, draft))

        result.retrieved_evidence_count = len(evidence)
        if not evidence:
            missing = [n.split(": ", 1)[1] for n in notes if n.startswith("out_of_scope")]
            result.answer_text = ("Insufficient evidence: the selected documents do not mention "
                                  f"{' / '.join(missing)}." if missing else
                                  "No relevant evidence found in the selected documents for this question.")
            result.gate_explanation = "Key terms of the question are absent from the selected documents." if missing else None
            return self._finish(result, t0, user_id, "no_hits", notes)
        notes += [n for _, d in drafts for n in d.notes]
        if any(n.startswith(("llm_fallback", "provider_error")) for n in notes):
            result.provider_used = f"{self.local.name} (fallback from {self.provider.name})"
        return self._verify_and_release(result, drafts, evidence, docs, t0, user_id, notes, questions, skipped)

    # ------------------------------------------------------------------ whole-document requests
    def _document(self, req, intent, scope, filenames, result, t0, user_id):
        if len(scope) != 1:
            result.answer_text = (f"{len(scope)} documents are in scope. Select one document (or name its file type, "
                                  f"e.g. 'the audio file') to get its full text or summary.")
            result.gate_explanation = "Whole-document requests need exactly one document."
            return self._finish(result, t0, user_id, "ambiguous_document")
        did = scope[0]
        units = storage.load_evidence_for_docs([did])
        result.retrieved_evidence_count = len(units)
        draft = self.local.document_answer(intent, units, filenames[did])
        for c in draft.claims:
            c.question = req.query
        ev = {u.evidence_id: u for u in units}
        docs = {did: storage.get_document(did)}
        result.provider_used = self.local.name
        return self._verify_and_release(result, [(req.query, draft)], ev, docs, t0, user_id, [])

    @staticmethod
    def _with_neighbours(ev: List[EvidenceUnit], scope_units: List[EvidenceUnit], k: int = 2) -> List[EvidenceUnit]:
        """Speech segments split sentences; add the k segments either side of each retrieved one."""
        if not any(u.source_type == "audio_segment" for u in ev):
            return ev
        by_doc: Dict[str, List[EvidenceUnit]] = {}
        for u in scope_units:
            if u.source_type == "audio_segment":
                by_doc.setdefault(u.document_id, []).append(u)
        for segs in by_doc.values():
            segs.sort(key=lambda u: u.timestamp_start_ms or 0)
        have = {u.evidence_id for u in ev}
        out = list(ev)
        for u in ev:
            if u.source_type != "audio_segment":
                continue
            segs = by_doc.get(u.document_id, [])
            i = next((n for n, x in enumerate(segs) if x.evidence_id == u.evidence_id), None)
            if i is None:
                continue
            for x in segs[max(0, i - k): i + k + 1]:
                if x.evidence_id not in have:
                    have.add(x.evidence_id)
                    out.append(x)
        return out

    def _narrow_by_hints(self, intent, docs, query) -> List[str]:
        """'the wav file', 'the video', or a file name narrows the scope when it matches selected documents."""
        ql = set(tokens(query))
        named = [did for did, d in docs.items()
                 if sum(1 for t in set(tokens(d.filename.rsplit(".", 1)[0])) if len(t) >= 4 and t in ql) >= 2]
        if named and len(named) < len(docs):
            return named
        if intent.modalities:
            hinted = [did for did, d in docs.items() if d.modality in intent.modalities]
            if hinted:
                return hinted
        return list(docs)

    # ------------------------------------------------------------------ verification and release
    def _verify(self, c: DraftClaim, ev_by_id: Dict[str, EvidenceUnit]) -> ClaimVerdict:
        valid = [e for e in c.cited_evidence_ids if e in ev_by_id]
        if not valid:
            return ClaimVerdict(claim_text=c.text, cited_evidence_ids=c.cited_evidence_ids,
                                entailment_label="no_citation", entailment_score=0.0, origin=c.origin)
        units = [ev_by_id[e] for e in valid]
        located = any(w in c.text.lower() for w in LOCATION_WORDS)
        ev_text = " ".join((f"{u.location_str()}: {u.text}" if located else u.text) for u in units)
        q = c.question or ""

        if c.quote and not contains_fuzzy(" ".join(u.text for u in units), c.quote):
            return ClaimVerdict(claim_text=c.text, cited_evidence_ids=valid, entailment_label="no_citation",
                                entailment_score=0.0, origin=c.origin)
        if c.origin in COMPUTED:
            ent = self.scorer.score_claim(c.quote or c.text, ev_text)
            claim_nums = {n.rstrip(".,") for n in NUMBER.findall(c.text)}
            ev_nums = {n.rstrip(".,") for n in NUMBER.findall(ev_text)}
            if claim_nums - ev_nums:
                return ClaimVerdict(claim_text=c.text, cited_evidence_ids=valid, entailment_label="not_entailed",
                                    entailment_score=0.0, relevance_score=1.0, origin=c.origin)
            rel = 1.0
        else:
            ent = self.scorer.score_claim(c.text, ev_text, query=q)
            rel = relevance(q, f"{c.text} {c.quote or ''}")
        if rel < RELEVANCE_MIN:
            return ClaimVerdict(claim_text=c.text, cited_evidence_ids=valid, entailment_label="not_relevant",
                                entailment_score=0.0, relevance_score=rel, origin=c.origin)
        label, base = ent.label, ent.score
        p_ent = p_con = None
        if self.nli is not None and c.origin not in COMPUTED:
            try:
                r = self.nli.score(" ".join(u.text for u in units), c.text)
                p_ent, p_con = round(r["entailment"], 4), round(r["contradiction"], 4)
                if p_con > 0.6 and p_con > p_ent:
                    label, base = "not_entailed", 0.0          # the evidence says the opposite
                else:
                    base = 0.5 * base + 0.5 * p_ent
                    if label == "not_entailed" and p_ent > 0.8:
                        label = "partially_entailed"
            except Exception as e:
                logger.warning("NLI skipped: %s", e)
        ai_only = all(u.source_type == AI_SOURCE for u in units)
        score = round(base * (0.4 + 0.6 * rel), 4)
        if ai_only:
            score = min(score, AI_CAP)
        return ClaimVerdict(claim_text=c.text, cited_evidence_ids=valid, entailment_label=label,
                            entailment_score=score, relevance_score=rel, origin=c.origin,
                            nli_entailment=p_ent, nli_contradiction=p_con, ai_generated_source=ai_only)

    def _verify_and_release(self, result, drafts, ev_by_id, docs, t0, user_id, notes, questions=None, skipped=None):
        verdicts: List[ClaimVerdict] = []
        answer_parts: List[str] = []
        outcome: Dict[str, QuestionPart] = {}
        for sq, draft in drafts:
            vs = [self._verify(c, ev_by_id) for c in draft.claims]
            for v in vs:
                v.question = sq
            verdicts.extend(vs)
            ok = [v for v in vs if v.entailment_label in ("entailed", "partially_entailed")]
            text = draft.answer_text if ok and len(ok) == len(vs) else " ".join(v.claim_text for v in ok)
            if ok:
                answer_parts.append(text)
            outcome[sq] = QuestionPart(
                question=sq, answered=bool(ok), answer=text if ok else "",
                reason=None if ok else "Passages were found but none passed verification for this question.",
                document_ids=sorted({ev_by_id[e].document_id for v in ok for e in v.cited_evidence_ids if e in ev_by_id}))

        gate = decide(verdicts, len(ev_by_id))
        result.status, result.overall_confidence = gate.status, gate.overall_confidence
        result.claim_verdicts, result.gate_explanation = verdicts, gate.explanation
        # Several questions in one message: report each one, including those the documents do not answer.
        if questions and len(questions) > 1:
            result.parts = [outcome.get(q) or QuestionPart(question=q, reason=(skipped or {}).get(q, "Not answered."))
                            for q in questions]
            done = sum(p.answered for p in result.parts)
            if 0 < done < len(result.parts):
                answer_parts = [f"{p.answer}" if p.answered else f"Not answered — “{p.question}”: {p.reason}"
                                for p in result.parts]
                result.gate_explanation = f"Answered {done} of {len(result.parts)} questions. " + (gate.explanation or "")

        seen = set()
        for v in verdicts:
            if v.entailment_label not in ("entailed", "partially_entailed"):
                continue
            for eid in v.cited_evidence_ids:
                eu = ev_by_id.get(eid)
                if eid in seen or not eu or eu.document_id not in result.scoped_document_ids:
                    continue
                seen.add(eid)
                d = docs.get(eu.document_id) or storage.get_document(eu.document_id)
                result.citations.append(Citation(
                    evidence_id=eid, document_id=eu.document_id, filename=d.filename if d else "Document",
                    location=eu.location_str(), quoted_text=eu.text[:400], entailment_score=v.entailment_score,
                    modality=eu.modality.value, page_number=eu.page_number,
                    timestamp_start_ms=eu.timestamp_start_ms, timestamp_end_ms=eu.timestamp_end_ms,
                    source_type=eu.source_type, question=v.question))

        if result.status in (AnswerStatus.ANSWERED, AnswerStatus.ANSWERED_LOW_CONFIDENCE):
            result.answer_text = "\n\n".join(answer_parts)
        else:
            result.answer_text = f"Insufficient evidence to answer reliably. {gate.explanation}"
        return self._finish(result, t0, user_id, "complete", notes)

    # ------------------------------------------------------------------ audit trail
    def _finish(self, r: AnswerResult, t0: float, uid: str, stage: str, notes=None) -> AnswerResult:
        r.latency_ms = round((time.time() - t0) * 1000, 2)
        try:
            storage.audit_write(uid, r.query_id, stage, {
                "query": r.query, "intent": r.intent, "status": r.status.value, "confidence": r.overall_confidence,
                "gate": r.gate_explanation, "provider": r.provider_used, "scope": r.scoped_document_ids,
                "evidence_considered": r.retrieved_evidence_count, "latency_ms": r.latency_ms,
                "claims": [v.model_dump() for v in r.claim_verdicts],
                "citations": [c.model_dump() for c in r.citations],
                "notes": notes or [],
            }, r.workspace_id)
            cited = {c.document_id: c.filename for c in r.citations}
            storage.save_query_history(uid, r.query_id, r.query, r.status.value, r.overall_confidence, r.answer_text,
                                       extra={"scoped_document_ids": r.scoped_document_ids,
                                              "citations_count": len(r.citations), "filenames": cited,
                                              "cited": [{"document_id": c.document_id, "filename": c.filename,
                                                         "location": c.location, "evidence_id": c.evidence_id}
                                                        for c in r.citations],
                                              "provider": r.provider_used, "intent": r.intent,
                                              "parts": [p.model_dump() for p in r.parts]})
        except Exception:
            logger.exception("Audit write failed")
        return r

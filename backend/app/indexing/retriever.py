"""Scoped retriever: hybrid BM25 + TF-IDF over the selected documents only, using cached per-document indexes."""
from __future__ import annotations
import re, math
from typing import List, Tuple
from app.schemas import EvidenceUnit
from app import storage

_TOK = re.compile(r"[a-z0-9]+")
_STOP_WORDS = {"what", "is", "the", "are", "of", "in", "for", "to", "a", "an", "and", "or", "on", "at", "by", "from", "with", "about", "show", "tell", "me", "how", "many", "which", "who"}

def _tok(t: str) -> list[str]:
    return _TOK.findall(t.lower())

def _stem(w: str) -> str:
    """Lightweight rule-based stemmer for plurals, gerunds, and past tense."""
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("es") and len(w) > 3 and not w.endswith("ses"):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 2:
        return w[:-1]
    if w.endswith("ing") and len(w) > 5:
        return w[:-3]
    if w.endswith("ed") and len(w) > 4:
        return w[:-2]
    return w

def _meaningful_toks(t: str) -> list[str]:
    return [w for w in _tok(t) if w not in _STOP_WORDS]

class ScopedRetriever:
    def __init__(self, min_relevance_threshold: float = 0.012):
        self.min_relevance_threshold = min_relevance_threshold

    def search(self, query: str, document_ids: List[str], top_k: int = 10) -> List[Tuple[EvidenceUnit, float]]:
        if not document_ids:
            return []

        from app.indexing.index_cache import scope_index
        idx = scope_index(document_ids)
        units = idx.search_units
        if not units:
            return []

        q_clean = query.strip().lower()
        q_tokens = _tok(q_clean)
        q_content_tokens = _meaningful_toks(q_clean) or q_tokens
        if not q_tokens:
            return []

        q_stemmed = [_stem(w) for w in q_content_tokens]
        # business synonyms (text_utils.CONCEPT_GROUPS) widen recall; verification still checks every claim
        from app.reasoning.text_utils import CONCEPT_GROUPS, stem as _s2
        for g in CONCEPT_GROUPS:
            words = g.split()
            if any(_s2(w) in {_s2(t) for t in q_content_tokens} for w in words):
                q_stemmed += [_stem(w) for w in words if _stem(w) not in q_stemmed]

        # 1. BM25 and 2. TF-IDF (word + 2-gram) from the cached index: only units sharing a term are scored
        bm25_scores = idx.bm25(q_stemmed)
        sims = idx.tfidf(q_clean)

        # 3. Exact phrase / key term bonus, for candidate units
        query_numbers = re.findall(r"\b\d+[\.,]?\d*%?\b", q_clean)
        candidates = set(bm25_scores) | set(sims)
        phrase_bonuses: dict = {}
        for i in candidates:
            u_lower = units[i].text.lower()
            u_stemmed_set = idx.rtf[i]
            bonus = 0.0
            if len(q_clean) > 8 and q_clean in u_lower:
                bonus += 0.35
            for qw, qs in zip(q_content_tokens, q_stemmed):
                if qw in u_lower or qs in u_stemmed_set:
                    bonus += 0.1
            if len(q_content_tokens) >= 2:
                for j in range(len(q_content_tokens) - 1):
                    if f"{q_content_tokens[j]} {q_content_tokens[j + 1]}" in u_lower:
                        bonus += 0.2
            if query_numbers and any(qn in u_lower for qn in query_numbers):
                bonus += 0.25
            phrase_bonuses[i] = bonus

        # 4. Reciprocal rank fusion with phrase boost (ties keep storage order, as before)
        fused: dict = {}
        for scores in (bm25_scores, sims):
            ranked = sorted(((k, v) for k, v in scores.items() if v > 0), key=lambda x: (-x[1], x[0]))
            for rank, (k, _) in enumerate(ranked, 1):
                fused[k] = fused.get(k, 0.0) + 1.0 / (50 + rank)
        for k, bonus in phrase_bonuses.items():
            if fused.get(k, 0) > 0 or bonus > 0:
                fused[k] = fused.get(k, 0.0) + bonus * 0.05
        fused_scores = fused

        # Deduplicate and sort
        scored_units = []
        seen_texts = set()
        # only the best-ranked candidates are needed (top_k plus room for duplicates and per-document interleaving)
        for k, score in sorted(fused_scores.items(), key=lambda x: (-x[1], x[0]))[:max(300, top_k * 20)]:
            if score <= 0:
                continue
            u = units[k]
            norm_snippet = " ".join(u.text.split()[:25]).lower()
            if norm_snippet in seen_texts:
                continue
            seen_texts.add(norm_snippet)
            scored_units.append((u, score))

        if not scored_units:
            return []

        # If top score has zero lexical overlap with query tokens, return empty
        top_unit = scored_units[0][0]
        top_stemmed = set([_stem(w) for w in _tok(top_unit.text)])
        overlap = set(q_stemmed) & top_stemmed
        if not overlap:
            return []

        # Ensure diversity across documents if multiple documents were requested
        if len(document_ids) > 1 and len(scored_units) > 1:
            doc_buckets = {}
            for u, s in scored_units:
                doc_buckets.setdefault(u.document_id, []).append((u, s))
            interleaved = []
            while len(interleaved) < top_k and any(doc_buckets.values()):
                for did in list(doc_buckets.keys()):
                    if doc_buckets[did]:
                        interleaved.append(doc_buckets[did].pop(0))
                        if len(interleaved) >= top_k:
                            break
            return interleaved

        return scored_units[:top_k]

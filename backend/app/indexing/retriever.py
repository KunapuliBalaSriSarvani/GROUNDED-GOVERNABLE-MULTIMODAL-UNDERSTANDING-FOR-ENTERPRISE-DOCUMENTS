"""Scoped retriever: builds per-query index from specified docs only with hybrid BM25 + TF-IDF and relevance gating."""
from __future__ import annotations
import re, math
from typing import List, Tuple
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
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

        all_units = storage.load_evidence_for_docs(document_ids)
        # Filter: skip image_whole placeholders and very short units
        units = [u for u in all_units if u.source_type != "image_whole" and len(u.text.strip()) > 3]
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

        # Corpus with stemmed tokens to handle plural/singular mismatch (e.g. contact vs contacts)
        corpus = [[_stem(w) for w in _tok(u.text)] for u in units]

        # 1. BM25 scoring on stemmed corpus
        try:
            bm25 = BM25Okapi(corpus)
            bm25_scores = bm25.get_scores(q_stemmed)
        except Exception:
            bm25_scores = [0.0] * len(units)

        # 2. TF-IDF scoring (word + 2-gram)
        try:
            vec = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=1)
            mat = vec.fit_transform([u.text for u in units])
            sims = cosine_similarity(vec.transform([q_clean]), mat)[0]
        except Exception:
            sims = [0.0] * len(units)

        # 3. Exact phrase / key term matching bonus
        phrase_bonuses = []
        for i, u in enumerate(units):
            u_lower = u.text.lower()
            u_stemmed_set = set(corpus[i])
            bonus = 0.0

            # Match exact phrase
            if len(q_clean) > 8 and q_clean in u_lower:
                bonus += 0.35

            # Match key query terms even with morphological difference
            for qw, qs in zip(q_content_tokens, q_stemmed):
                if qw in u_lower or qs in u_stemmed_set:
                    bonus += 0.1

            # Match 2+ content words together
            if len(q_content_tokens) >= 2:
                for j in range(len(q_content_tokens) - 1):
                    pair = f"{q_content_tokens[j]} {q_content_tokens[j+1]}"
                    if pair in u_lower:
                        bonus += 0.2

            # Number matching bonus: if query asks for a number and chunk has numbers
            query_numbers = re.findall(r"\b\d+[\.,]?\d*%?\b", q_clean)
            if query_numbers and any(qn in u_lower for qn in query_numbers):
                bonus += 0.25

            phrase_bonuses.append(bonus)

        # 4. Reciprocal rank fusion with phrase boost
        bm25_ranking = sorted(enumerate(bm25_scores), key=lambda x: x[1], reverse=True)
        tfidf_ranking = sorted(enumerate(sims), key=lambda x: x[1], reverse=True)

        fused_scores = [0.0] * len(units)
        for rank, (idx, score) in enumerate([(k, s) for k, s in bm25_ranking if s > 0], 1):
            fused_scores[idx] += 1.0 / (50 + rank)
        for rank, (idx, score) in enumerate([(k, s) for k, s in tfidf_ranking if s > 0], 1):
            fused_scores[idx] += 1.0 / (50 + rank)

        # Add phrase bonus
        for idx in range(len(units)):
            if fused_scores[idx] > 0 or phrase_bonuses[idx] > 0:
                fused_scores[idx] += phrase_bonuses[idx] * 0.05

        # Deduplicate and sort
        scored_units = []
        seen_texts = set()
        for idx, score in sorted(enumerate(fused_scores), key=lambda x: x[1], reverse=True):
            if score <= 0:
                continue
            u = units[idx]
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

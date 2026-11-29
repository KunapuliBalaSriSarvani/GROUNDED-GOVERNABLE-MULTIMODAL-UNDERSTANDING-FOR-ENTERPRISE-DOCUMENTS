"""Claim verification with informativeness penalty and clean numerical fact checking."""
from __future__ import annotations
import re
from dataclasses import dataclass
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?%?")
_W = re.compile(r"[a-z0-9]+")

@dataclass
class EntailmentResult:
    label: str
    score: float

class LexicalEntailmentScorer:
    def score_claim(self, claim: str, evidence: str, query: str = "") -> EntailmentResult:
        if not evidence.strip():
            return EntailmentResult("not_entailed", 0.0)

        cw = set(_W.findall(claim.lower()))
        ew = set(_W.findall(evidence.lower()))
        qw = set(_W.findall(query.lower())) if query else set()

        if not cw:
            return EntailmentResult("not_entailed", 0.0)

        overlap = len(cw & ew) / len(cw)

        try:
            v = TfidfVectorizer(stop_words="english").fit([claim, evidence])
            m = v.transform([claim, evidence])
            cos = float(cosine_similarity(m[0], m[1])[0][0])
        except Exception:
            cos = 0.0

        # Numbers extraction without trailing sentence punctuation
        cn = {n.rstrip(".,") for n in _NUM.findall(claim) if n.rstrip(".,")}
        en = {n.rstrip(".,") for n in _NUM.findall(evidence) if n.rstrip(".,")}

        # Check if claim introduces fabricated numerical values
        num_pen = 0.5 * (len(cn - en) / len(cn)) if cn and (cn - en) else 0.0

        # Informativeness penalty: if answer adds <2 new words beyond query, penalize
        # However, if the claim provides verified numbers from the evidence, it is concrete and informative
        info_pen = 0.0
        if qw:
            new_info = cw - qw
            if len(new_info) < 2:
                if cn and cn <= en:
                    info_pen = 0.0
                else:
                    info_pen = 0.4 if len(cw) <= 3 else 0.3

        combined = max(0.0, min(0.85, 0.5 * overlap + 0.5 * cos - num_pen - info_pen))

        if num_pen > 0:
            label = "not_entailed"
            combined = min(combined, 0.20)
        elif combined >= 0.55:
            label = "entailed"
        elif combined >= 0.25:
            label = "partially_entailed"
        else:
            label = "not_entailed"

        return EntailmentResult(label, round(combined, 4))

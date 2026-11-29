"""Question intent detection: decides which grounded answering strategy applies."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import List, Optional, Set
from app.schemas import Modality

DOCUMENT_TEXT = "document_text"
SUMMARY = "summary"
REGION = "region"
SUPERLATIVE = "superlative"
PAGE_LOCATION = "page_location"
QA = "qa"

_MODALITY_WORDS = {
    Modality.AUDIO: r"\b(audio|wav|mp3|m4a|recording|recorded|speech|voice|call|podcast)\b",
    Modality.VIDEO: r"\b(video|mp4|mov|clip|footage)\b",
    Modality.PDF: r"\b(pdf)\b",
    Modality.IMAGE: r"\b(image|picture|photo|png|jpe?g|screenshot|dashboard|poster|scan)\b",
    Modality.TEXT: r"\b(txt|text file|notes|markdown)\b",
    Modality.WORD: r"\b(word file|word document|docx)\b",
    Modality.SPREADSHEET: r"\b(excel|xlsx|spreadsheet|workbook)\b",
    Modality.SLIDES: r"\b(powerpoint|pptx|slide deck|presentation|deck)\b",
}

_DOC_TEXT = re.compile(
    r"\btranscri(be|pt|ption)\b"
    r"|\b(full|whole|entire|complete|all( of)?( the)?)\s+(text|content|contents|words)\b"
    r"|\b(give|show|get|display|print|extract|provide|read|return|share)\b[^?]{0,40}\b(text|content|contents|words)\b[^?]{0,10}\b(of|in|from|inside)\b"
    r"|\bwhat (does|did) (the|this|my)\s+(audio|recording|video|file|document|speaker)\s+say\b"
    r"|\bread (it|out|aloud)\b",
    re.I,
)
_SUMMARY = re.compile(
    r"\bsummar(y|ise|ize|ization|isation)\b|\boverview\b|\b(key|main) (points|ideas|takeaways)\b"
    r"|\bwhat\s+(is|are)\s+(this|the|these|my)\s+(document|file|audio|recording|video|pdf|image|text)s?\s+about\b",
    re.I,
)
_REGION = re.compile(
    r"\b(top|upper|bottom|lower)[\s-]*(left|right)\b|\b(top|bottom|upper|lower|left|right)\s+(section|part|corner|side|half|area|panel)\b"
    r"|\b(centre|center|middle)\s+(section|part|area|panel)\b",
    re.I,
)
_SUPERLATIVE = re.compile(r"\b(highest|lowest|maximum|minimum|max|min|largest|smallest|greatest|least|most|fewest|best|worst|top|bottom)\b", re.I)
_PAGE = re.compile(r"\b(which|what)\s+page\b|\bon\s+which\s+page\b|\bpage\s+number\s+(of|for)\b", re.I)


@dataclass
class Intent:
    kind: str
    question: str
    modalities: Set[Modality] = field(default_factory=set)
    direction: Optional[str] = None      # superlative: "max" | "min"
    region: Optional[str] = None         # region: e.g. "top-right"


def modality_hints(q: str) -> Set[Modality]:
    return {m for m, pat in _MODALITY_WORDS.items() if re.search(pat, q, re.I)}


def classify(q: str) -> Intent:
    mods = modality_hints(q)
    if _DOC_TEXT.search(q):
        return Intent(DOCUMENT_TEXT, q, mods)
    if _SUMMARY.search(q):
        return Intent(SUMMARY, q, mods)
    m = _REGION.search(q)
    if m:
        ql = q.lower()
        v = "top" if re.search(r"\b(top|upper)\b", ql) else "bottom" if re.search(r"\b(bottom|lower)\b", ql) else "middle"
        h = "left" if "left" in ql else "right" if "right" in ql else "centre"
        return Intent(REGION, q, mods, region=f"{v}-{h}")
    m = _SUPERLATIVE.search(q)
    # "maximum duration" / "minimum score required" ask for a stated limit, not a comparison between items.
    if m and m.group(1).lower() in ("maximum", "minimum", "max", "min", "most", "least", "top", "bottom", "best", "worst") \
            and not re.search(r"\b(which|who|among|across|of all|compared|between)\b", q, re.I):
        m = None
    if m:
        w = m.group(1).lower()
        direction = "min" if w in ("lowest", "minimum", "min", "smallest", "least", "fewest", "worst", "bottom") else "max"
        return Intent(SUPERLATIVE, q, mods, direction=direction)
    if _PAGE.search(q):
        return Intent(PAGE_LOCATION, q, mods)
    return Intent(QA, q, mods)


def split_questions(q: str) -> List[str]:
    """'What is the purpose? What is the policy ID?' -> two questions; a single question is returned unchanged."""
    parts = [p.strip() for p in re.split(r"\?+", q) if p.strip()]
    parts = [p for p in parts if len(p.split()) >= 2]
    if len(parts) <= 1:
        return [q.strip()]
    return [p + "?" for p in parts[:4]]

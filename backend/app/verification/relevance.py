"""Question-claim relevance: a claim can be fully supported by a document and still not answer the question.

relevance = share of the question's key terms (stemmed, stopwords and generic words removed) that appear in
the claim or its quote, halved when the question asks for a number and the claim contains none.
"""
from __future__ import annotations
from app.reasoning.extractive import NUMERIC_Q
from app.reasoning.text_utils import content_terms, has_number, stems

RELEVANCE_MIN = 0.5


def relevance(question: str, claim_text: str) -> float:
    terms = content_terms(question)
    if not terms:
        return 1.0
    have = set(stems(claim_text))
    score = sum(1 for t in terms if t in have) / len(terms)
    if NUMERIC_Q.search(question) and not has_number(claim_text):
        score *= 0.5
    return round(score, 4)


def absent_terms(question: str, vocabulary: set) -> list:
    """Key words of the question (as the user wrote them) that occur nowhere in the selected documents."""
    from app.reasoning.text_utils import GENERIC, STOPWORDS, stem, tokens
    out = []
    for w in tokens(question):
        if w in STOPWORDS or w in GENERIC or stem(w) in vocabulary or w in out:
            continue
        out.append(w)
    return out


def out_of_scope(question: str, vocabulary: set) -> bool:
    """True when the documents cannot answer: a number in the question is absent, or over a third of its key terms are."""
    terms = content_terms(question)
    if not terms:
        return False
    missing = [t for t in terms if t not in vocabulary]
    if any(t[0].isdigit() for t in missing):
        return True
    if len(terms) <= 2:
        return len(missing) == len(terms)
    return len(missing) / len(terms) > 0.34

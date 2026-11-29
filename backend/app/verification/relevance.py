"""Question-claim relevance: a claim can be fully supported by a document and still not answer the question.

relevance = share of the question's key terms (stemmed, stopwords and generic words removed) that appear in
the claim or its quote (directly or as a listed business synonym, see text_utils.CONCEPT_GROUPS), halved when the question asks for a number and the claim contains none.
"""
from __future__ import annotations
from app.reasoning.extractive import NUMERIC_Q
from app.reasoning.text_utils import content_terms, focus_term, has_number, matched_share, novel_terms, stems, term_in

RELEVANCE_MIN = 0.5


def relevance(question: str, claim_text: str) -> float:
    terms = content_terms(question)
    if not terms:
        return 1.0
    if not novel_terms(question, claim_text):
        return 0.0          # repeats the question (a heading or a label without its value): not an answer
    focus = focus_term(question)
    if focus and not term_in(focus, set(stems(claim_text))):
        return 0.0          # "the PRICE of the course": a passage about the course without a price does not answer
    score = matched_share(terms, stems(claim_text))
    if NUMERIC_Q.search(question) and not has_number(claim_text):
        score *= 0.5
    return round(score, 4)


def absent_terms(question: str, vocabulary: set) -> list:
    """Key words of the question (as the user wrote them) that occur nowhere in the selected documents."""
    from app.reasoning.text_utils import GENERIC, STOPWORDS, stem, tokens
    out = []
    for w in tokens(question):
        if w in STOPWORDS or w in GENERIC or term_in(stem(w), vocabulary) or w in out:
            continue
        out.append(w)
    return out


def out_of_scope(question: str, vocabulary: set) -> bool:
    """True when the documents cannot answer: a number in the question is absent, a two-term question misses
    either term, or over a third of a longer question's key terms are absent
    (each term may be matched through its business synonyms)."""
    terms = content_terms(question)
    if not terms:
        return False
    missing = [t for t in terms if not term_in(t, vocabulary)]
    if any(any(ch.isdigit() for ch in t) for t in missing):
        return True         # a number or code in the question ("tier 4", "P4", "2035") that no document contains
    focus = focus_term(question)
    if focus and not term_in(focus, vocabulary):
        return True
    if not missing:
        return False
    if len(terms) <= 2:
        return True
    return len(missing) / len(terms) > 0.34

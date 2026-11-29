"""v6 answering rules found through the blind-benchmark error analysis. Each test uses its own small document,
not the benchmark files, so the rules are checked as general behaviour."""
import pytest
from app import storage
from app.reasoning.pipeline import QueryPipeline
from app.reasoning.providers import EvidenceSynthesisProvider
from app.reasoning.text_utils import novel_terms, stem, tokens
from app.schemas import DocumentRecord, EvidenceUnit, Modality, QueryRequest

PIPE = QueryPipeline(EvidenceSynthesisProvider())


def _doc(user, texts, source="text_chunk", modality=Modality.TEXT, **kw):
    d = DocumentRecord(filename=f"{user}.txt", modality=modality, mime_type="text/plain", size_bytes=1, sha256=user,
                       user_id=user, status="ready")
    units = [EvidenceUnit(document_id=d.document_id, modality=modality, source_type=source, text=t,
                          extraction_method="test", **kw) for t in texts]
    d.evidence_unit_count = len(units)
    storage.save_document(d)
    storage.save_evidence(units)
    return d


def ask(user, q):
    return PIPE.answer(QueryRequest(query=q), user)


def test_thousands_separator_is_one_number():
    assert "4500" in tokens("Tier 1 allowance is 4,500 INR") and "4" not in tokens("4,500")


def test_doubled_consonant_stem():
    assert stem("submitted") == stem("submit") and stem("planned") == stem("plan")


def test_novelty_rejects_echo():
    assert not novel_terms("What is the SLA compliance?", "SLA COMPLIANCE")
    assert novel_terms("What is the SLA compliance?", "SLA COMPLIANCE: 93.5%") == {"93.5"}


def test_markdown_headings_are_context_not_answers():
    _doc("u_md", ["## Payment\nInvoices are paid within 45 days of receipt.\n\n## Warranty\nParts carry a 12-month warranty."])
    r = ask("u_md", "What is the payment period for invoices?")
    assert r.status.value == "answered" and "45 days" in r.answer_text and "##" not in r.answer_text


def test_numbered_item_absent_means_abstain():
    _doc("u_tier", ["Tier 1 cities: allowance 4,500 INR per day.", "Tier 2 cities: allowance 3,000 INR per day."])
    assert ask("u_tier", "What is the allowance in Tier 2 cities?").status.value == "answered"
    assert ask("u_tier", "What is the allowance in Tier 4 cities?").status.value.startswith("abstained")


def test_code_absent_means_abstain():
    _doc("u_code", ["| Priority | Open | SLA target |\n| P1 | 3 | 4 h |\n| P2 | 11 | 8 h |"], source="text_table")
    assert "8 h" in ask("u_code", "What is the SLA target for P2?").answer_text
    assert ask("u_code", "What is the SLA target for P4?").status.value.startswith("abstained")


def test_table_label_matched_by_code():
    _doc("u_lbl", ["| Priority | Open | Resolved |\n| P1 Critical | 3 | 12 |\n| P2 High | 11 | 39 |"], source="text_table")
    r = ask("u_lbl", "How many P2 incidents were resolved?")
    assert r.status.value == "answered" and "39" in r.answer_text


def test_table_attribute_must_be_a_column():
    _doc("u_attr", ["| Department | Employees | Completed |\n| Support | 80 | 68 |\n| Sales | 40 | 30 |"], source="text_table")
    r = ask("u_attr", "How many Support employees are pending?")
    assert r.status.value.startswith("abstained"), r.answer_text


@pytest.mark.parametrize("q,col,val", [("Which team has the most pending tickets?", "Pending", "9"),
                                       ("Which team has the highest resolution rate?", "Rate", "97%")])
def test_superlative_column_choice(q, col, val):
    user = "u_sup_" + col
    _doc(user, ["| Team | Tickets | Pending | Rate |\n| Alpha | 120 | 9 | 90% |\n| Beta | 140 | 4 | 97% |"], source="text_table")
    r = ask(user, q)
    assert r.status.value == "answered" and col in r.answer_text and val in r.answer_text, r.answer_text

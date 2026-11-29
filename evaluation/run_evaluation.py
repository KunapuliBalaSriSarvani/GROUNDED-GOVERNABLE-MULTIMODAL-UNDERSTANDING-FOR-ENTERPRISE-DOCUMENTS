"""Reproducible evaluation: fixture questions (4 media) + held-out document, release vs BM25 top-1 baseline (B0).

Usage (from the repository root):  python evaluation/run_evaluation.py
Writes evaluation/results/{fixture,heldout}.json and evaluation/results/summary.md
"""
import json, os, statistics, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "backend" / "tests" / "fixtures"
OUT = Path(__file__).resolve().parent / "results"
os.environ["MMQA_DATA_DIR"] = tempfile.mkdtemp(prefix="eval_")
os.environ["MMQA_SKIP_DOTENV"] = "1"
os.environ.pop("LLM_API_KEY", None)
sys.path.insert(0, str(ROOT / "backend"))

from rank_bm25 import BM25Okapi                                    # noqa: E402
from app import storage                                            # noqa: E402
from app.indexing.retriever import _stem, _tok                    # noqa: E402
from app.ingestion.pipeline import ingest_file                     # noqa: E402
from app.reasoning.pipeline import QueryPipeline                   # noqa: E402
from app.reasoning.providers import EvidenceSynthesisProvider      # noqa: E402
from app.schemas import QueryRequest                               # noqa: E402

storage.init_db()
PIPE = QueryPipeline(EvidenceSynthesisProvider())


def b0(question, doc_ids):
    """Baseline: the single highest-ranked BM25 unit, always 'answered'."""
    units = [u for u in storage.load_evidence_for_docs(doc_ids) if len(u.text.strip()) > 3 and u.source_type != "image_whole"]
    scores = BM25Okapi([[_stem(w) for w in _tok(u.text)] for u in units]).get_scores([_stem(w) for w in _tok(question)])
    return units[max(range(len(units)), key=lambda j: scores[j])].text


def hit(text, gold):
    return gold is not None and any(g.lower() in text.lower() for g in gold)


def run(items, scope_ids, user):
    rows = []
    for it in items:
        ids = scope_ids(it)
        lat = []
        for _ in range(5):
            r = PIPE.answer(QueryRequest(query=it["q"], document_ids=ids), user)
            lat.append(r.latency_ms)
        answered = r.status.value.startswith("answered")
        base = b0(it["q"], ids)
        rows.append(dict(id=it["id"], kind=it["kind"], q=it["q"], status=r.status.value, confidence=r.overall_confidence,
                         answer=r.answer_text, citations=[c.location for c in r.citations], latency_ms=statistics.median(lat),
                         correct=(answered and hit(r.answer_text, it.get("gold"))) if it["kind"] == "ans" else not answered,
                         b0_correct=hit(base, it.get("gold")) if it["kind"] == "ans" else False, b0_len=len(base),
                         answer_len=len(r.answer_text)))
    return rows


def metrics(rows):
    ans = [r for r in rows if r["kind"] == "ans"]
    neg = [r for r in rows if r["kind"] != "ans"]
    answered = [r for r in ans if r["status"].startswith("answered")]
    correct = [r for r in answered if r["correct"]]
    return dict(answerable=len(ans), answered=len(answered), correct=len(correct),
                precision=round(100 * len(correct) / max(len(answered), 1), 1),
                coverage=round(100 * len(answered) / max(len(ans), 1), 1),
                negatives=len(neg), negatives_declined=sum(1 for r in neg if r["correct"]),
                b0_correct=sum(1 for r in ans if r["b0_correct"]),
                b0_precision=round(100 * sum(1 for r in ans if r["b0_correct"]) / max(len(ans), 1), 1),
                median_latency_ms=round(statistics.median(r["latency_ms"] for r in rows), 1))


# Fixture set: policy PDF, dashboard image, meeting transcript (stands in for audio), procedure video.
fx = {"PDF": "01_Enterprise_Training_Policy.pdf", "IMAGE": "02_Operations_Dashboard.png",
      "AUDIO*": "03_Operations_Meeting_TRANSCRIPT.txt", "VIDEO": "04_Training_Procedure_Video.mp4"}
docs = {k: ingest_file(v, (FIX / v).read_bytes(), "eval") for k, v in fx.items()}
fixture_q = json.loads((Path(__file__).parent / "fixture_questions.json").read_text())
fixture = run(fixture_q, lambda it: [docs[m].document_id for m in it["scope"]], "eval")

# Held-out document (never used to write or tune rules), as plain text.
held = ingest_file("H1.txt", (FIX / "H1_Lab_Equipment_Booking_Policy.txt").read_bytes(), "held")
heldout_q = json.loads((Path(__file__).parent / "heldout_questions.json").read_text())
heldout = run(heldout_q, lambda it: [held.document_id], "held")

OUT.mkdir(exist_ok=True)
(OUT / "fixture.json").write_text(json.dumps(fixture, indent=1))
(OUT / "heldout.json").write_text(json.dumps(heldout, indent=1))
m1, m2 = metrics(fixture), metrics(heldout)
lines = ["# Evaluation summary", "", "| Set | Answerable | Answered | Correct | Precision | Coverage | Unanswerable declined | B0 correct | Median latency |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
for name, m in (("Fixture (4 media)", m1), ("Held-out policy", m2)):
    lines.append(f"| {name} | {m['answerable']} | {m['answered']} | {m['correct']} | {m['precision']} % | {m['coverage']} % | "
                 f"{m['negatives_declined']} / {m['negatives']} | {m['b0_correct']} ({m['b0_precision']} %) | {m['median_latency_ms']} ms |")
lines += ["", "Wrong or declined answerable questions:", ""]
for r in fixture + heldout:
    if r["kind"] == "ans" and not r["correct"]:
        lines.append(f"- {r['id']} ({r['status']}): {r['q']} -> {r['answer'][:120]}")
(OUT / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

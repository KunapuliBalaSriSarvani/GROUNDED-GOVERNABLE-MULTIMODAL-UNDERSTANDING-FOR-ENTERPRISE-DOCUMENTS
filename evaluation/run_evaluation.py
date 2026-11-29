"""Reproducible evaluation for the paper and the viva.

Three question sets, all run through the same QueryPipeline the web app uses (local extractive engine, no LLM):
  * fixture   - 28 questions on the four project fixtures (written with the system; regression set)
  * heldout   - 13 questions on a policy the rules were never tuned on
  * benchmark - 52 questions on four new documents (PDF, dashboard PNG, contract text, onboarding video), written
                and committed before the first run (blind). Its first-run results are frozen in
                results/benchmark_first_run.json and never overwritten.

Reported: selective precision, coverage, unanswerable-declined rate, per-type and per-modality results, expected
calibration error (ECE), risk-coverage curve and AURC, latency p50/p95 over repeated runs, an ablation study and
the BM25 top-1 baseline (B0). Charts are written as PNG files for the paper.

Usage (repository root):  python evaluation/run_evaluation.py [--trials 30]
"""
import argparse, json, os, statistics, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "backend" / "tests" / "fixtures"
BENCH = Path(__file__).resolve().parent / "benchmark"
OUT = Path(__file__).resolve().parent / "results"
os.environ["MMQA_DATA_DIR"] = tempfile.mkdtemp(prefix="eval_")
os.environ["MMQA_SKIP_DOTENV"] = "1"
os.environ["MMQA_SEMANTIC"] = "off"
os.environ.pop("LLM_API_KEY", None)
sys.path.insert(0, str(ROOT / "backend"))

from rank_bm25 import BM25Okapi                                    # noqa: E402
from app import storage                                            # noqa: E402
from app.indexing.retriever import _stem, _tok                     # noqa: E402
from app.ingestion.pipeline import ingest_file                     # noqa: E402
from app.reasoning import pipeline as P                            # noqa: E402
from app.reasoning import text_utils as TU                         # noqa: E402
from app.reasoning.providers import EvidenceSynthesisProvider      # noqa: E402
from app.schemas import ClaimVerdict, QueryRequest                 # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--trials", type=int, default=30, help="repetitions per question for latency")
ARGS = ap.parse_args()
storage.init_db()


# ----------------------------------------------------------------------------- corpora
def load_sets():
    fx = {"PDF": "01_Enterprise_Training_Policy.pdf", "IMAGE": "02_Operations_Dashboard.png",
          "AUDIO*": "03_Operations_Meeting_TRANSCRIPT.txt", "VIDEO": "04_Training_Procedure_Video.mp4"}
    fdocs = {k: ingest_file(v, (FIX / v).read_bytes(), "eval_fx") for k, v in fx.items()}
    fixture = [dict(q, set="fixture", modality={"AUDIO*": "audio (transcript)"}.get(q["scope"][0], q["scope"][0].lower()),
                    scope=[fdocs[m].document_id for m in q["scope"]], user="eval_fx")
               for q in json.loads((Path(__file__).parent / "fixture_questions.json").read_text())]

    held = ingest_file("H1.txt", (FIX / "H1_Lab_Equipment_Booking_Policy.txt").read_bytes(), "eval_h")
    heldout = [dict(q, set="heldout", modality="text", type=q.get("type", "fact" if q["kind"] == "ans" else "neg"),
                    scope=[held.document_id], user="eval_h")
               for q in json.loads((Path(__file__).parent / "heldout_questions.json").read_text())]

    names = {"B1": "B1_Travel_Expense_Policy.pdf", "B2": "B2_Incident_Dashboard.png",
             "B3": "B3_Vendor_Contract_Summary.md", "B4": "B4_Onboarding_Video.mp4"}
    mods = {"B1": "pdf", "B2": "image", "B3": "text", "B4": "video"}
    bdocs = {k: ingest_file(v, (BENCH / "docs" / v).read_bytes(), "eval_b") for k, v in names.items()}
    bench = []
    for q in json.loads((BENCH / "benchmark_questions.json").read_text()):
        scope = [d.document_id for d in bdocs.values()] if q["doc"] == "ALL" else [bdocs[q["doc"]].document_id]
        bench.append(dict(q, set="benchmark", modality="mixed" if q["doc"] == "ALL" else mods[q["doc"]],
                          scope=scope, user="eval_b"))
    for q in fixture + heldout + bench:
        q["kind"] = "ans" if q["kind"] == "ans" else "neg"
        q.setdefault("type", "fact" if q["kind"] == "ans" else "unanswerable")
    for d in list(fdocs.values()) + [held] + list(bdocs.values()):
        assert d.status == "ready", f"{d.filename} failed: {d.processing_error}"
    return fixture, heldout, bench


# ----------------------------------------------------------------------------- running
def hit(text, gold):
    """Gold string found in the answer, ignoring case and spaces ("4 h" = "4h")."""
    norm = lambda x: "".join(x.lower().split())
    return gold is not None and any(norm(g) in norm(text) for g in gold)


def b0(question, doc_ids):
    """Baseline: the single highest-ranked BM25 unit, always 'answered'."""
    units = [u for u in storage.load_evidence_for_docs(doc_ids) if len(u.text.strip()) > 3 and u.source_type != "image_whole"]
    scores = BM25Okapi([[_stem(w) for w in _tok(u.text)] for u in units]).get_scores([_stem(w) for w in _tok(question)])
    return units[max(range(len(units)), key=lambda j: scores[j])].text


def run(items, pipe, trials=1):
    rows = []
    for it in items:
        lat = []
        for _ in range(trials):
            r = pipe.answer(QueryRequest(query=it["q"], document_ids=it["scope"]), it["user"])
            lat.append(r.latency_ms)
        answered = r.status.value.startswith("answered")
        correct = (answered and hit(r.answer_text, it.get("gold"))) if it["kind"] == "ans" else not answered
        rows.append(dict(id=it["id"], set=it["set"], kind=it["kind"], type=it.get("type", ""), modality=it["modality"],
                         q=it["q"], status=r.status.value, confidence=r.overall_confidence, answered=answered,
                         correct=correct, answer=r.answer_text, citations=[f"{c.filename}: {c.location}" for c in r.citations],
                         latencies=lat))
    return rows


def metrics(rows):
    ans = [r for r in rows if r["kind"] == "ans"]
    neg = [r for r in rows if r["kind"] == "neg"]
    answered = [r for r in ans if r["answered"]]
    correct = [r for r in answered if r["correct"]]
    wrong_released = [r for r in rows if r["answered"] and not r["correct"]]
    return dict(n=len(rows), answerable=len(ans), answered=len(answered), correct=len(correct),
                precision=round(100 * len(correct) / max(len(answered), 1), 1),
                coverage=round(100 * len(answered) / max(len(ans), 1), 1),
                negatives=len(neg), negatives_declined=sum(1 for r in neg if r["correct"]),
                wrong_released=len(wrong_released))


# ----------------------------------------------------------------------------- calibration and selective prediction
def ece(rows, bins=10):
    pts = [(r["confidence"], 1.0 if r["correct"] else 0.0) for r in rows if r["answered"]]
    if not pts:
        return 0.0, []
    total, out, table = len(pts), 0.0, []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        inb = [p for p in pts if lo <= p[0] < hi or (b == bins - 1 and p[0] == 1.0)]
        if inb:
            conf = sum(p[0] for p in inb) / len(inb)
            acc = sum(p[1] for p in inb) / len(inb)
            out += len(inb) / total * abs(acc - conf)
            table.append((lo, hi, len(inb), round(conf, 3), round(acc, 3)))
    return round(out, 4), table


def risk_coverage(rows):
    """Every question is a prediction; an abstention has confidence -1. Sweep the release threshold."""
    preds = sorted(((r["confidence"] if r["answered"] else -1.0, 0 if (r["answered"] and r["correct"]) else
                    (1 if r["answered"] else 0)) for r in rows), key=lambda x: -x[0])
    released = [p for p in preds if p[0] >= 0]
    curve, errs = [], 0
    for k, (_, e) in enumerate(released, 1):
        errs += e
        curve.append((k / len(rows), errs / k))
    aurc = sum(r for _, r in curve) / len(curve) if curve else 0.0
    return curve, round(aurc, 4)


def pctl(vals, p):
    v = sorted(vals)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))]


# ----------------------------------------------------------------------------- ablations
class Ablation:
    def __init__(self, name, apply, undo):
        self.name, self.apply, self.undo = name, apply, undo


def _no_verification(self, c, ev_by_id):
    valid = [e for e in c.cited_evidence_ids if e in ev_by_id]
    return ClaimVerdict(claim_text=c.text, cited_evidence_ids=valid, entailment_label="entailed" if valid else "no_citation",
                        entailment_score=0.9 if valid else 0.0, relevance_score=1.0, origin=c.origin)


_saved = {}
ABLATIONS = [
    Ablation("A1 no relevance check", lambda: _saved.update(rel=P.RELEVANCE_MIN) or setattr(P, "RELEVANCE_MIN", -1.0),
             lambda: setattr(P, "RELEVANCE_MIN", _saved["rel"])),
    Ablation("A2 no out-of-scope check", lambda: _saved.update(oos=P.out_of_scope) or setattr(P, "out_of_scope", lambda *a: False),
             lambda: setattr(P, "out_of_scope", _saved["oos"])),
    Ablation("A3 no claim verification", lambda: _saved.update(ver=P.QueryPipeline._verify) or setattr(P.QueryPipeline, "_verify", _no_verification),
             lambda: setattr(P.QueryPipeline, "_verify", _saved["ver"])),
    Ablation("A4 no business synonyms", lambda: (_saved.update(eq=dict(TU.EQUIV), cg=list(TU.CONCEPT_GROUPS)), TU.EQUIV.clear(), TU.CONCEPT_GROUPS.clear()),
             lambda: (TU.EQUIV.update(_saved["eq"]), TU.CONCEPT_GROUPS.extend(_saved["cg"]))),
]


# ----------------------------------------------------------------------------- charts
def charts(all_rows, ablation_rows, cal_table):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: charts skipped")
        return
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for name, rows, style in [("Full system", all_rows, "-")] + [(k, v, "--") for k, v in ablation_rows.items()]:
        curve, aurc = risk_coverage(rows)
        if curve:
            ax.plot([c for c, _ in curve], [r for _, r in curve], style, label=f"{name} (AURC {aurc:.4f})")
    ax.set_xlabel("Coverage (share of all questions answered)")
    ax.set_ylabel("Risk (share of released answers wrong)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, None)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "risk_coverage.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.plot([0, 1], [0, 1], ":", color="grey")
    if cal_table:
        ax.bar([(lo + hi) / 2 for lo, hi, *_ in cal_table], [a for *_, a in cal_table], width=0.09, alpha=0.7,
               label="Accuracy of released answers")
        ax.plot([c for *_, c, _ in cal_table], [a for *_, a in cal_table], "o", color="black", label="Mean confidence")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "reliability.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    fixture, heldout, bench = load_sets()
    items = fixture + heldout + bench
    pipe = P.QueryPipeline(EvidenceSynthesisProvider())
    OUT.mkdir(exist_ok=True)

    rows = run(items, pipe, trials=ARGS.trials)
    first = OUT / "benchmark_first_run.json"
    if not first.exists():
        first.write_text(json.dumps([r for r in rows if r["set"] == "benchmark"], indent=1))
    (OUT / "all_rows.json").write_text(json.dumps(rows, indent=1))

    # B0 baseline
    b0_rows = []
    for it in items:
        txt = b0(it["q"], it["scope"])
        b0_rows.append(dict(it, answered=True, confidence=1.0, kind=it["kind"],
                            correct=hit(txt, it.get("gold")) if it["kind"] == "ans" else False))

    ablation_rows = {}
    for ab in ABLATIONS:
        ab.apply()
        try:
            ablation_rows[ab.name] = run(items, P.QueryPipeline(EvidenceSynthesisProvider()))
        finally:
            ab.undo()

    lat = [x for r in rows for x in r["latencies"]]
    e, cal_table = ece(rows)
    _, aurc = risk_coverage(rows)
    charts(rows, ablation_rows, cal_table)

    L = ["# Evaluation results", "",
         f"Local extractive engine, no LLM. Latency over {ARGS.trials} runs per question "
         f"({len(lat)} timed queries): p50 {pctl(lat, 50):.1f} ms, p95 {pctl(lat, 95):.1f} ms.", "",
         "## Main results", "",
         "| Set | Questions | Answerable | Answered | Correct | Precision | Coverage | Unanswerable declined | Wrong answers released |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, sel in (("Fixture (regression)", "fixture"), ("Held-out policy", "heldout"), ("Blind benchmark", "benchmark"),
                      ("All", None)):
        m = metrics([r for r in rows if sel is None or r["set"] == sel])
        L.append(f"| {name} | {m['n']} | {m['answerable']} | {m['answered']} | {m['correct']} | {m['precision']} % | "
                 f"{m['coverage']} % | {m['negatives_declined']} / {m['negatives']} | {m['wrong_released']} |")
    if first.exists():
        fm = metrics(json.loads(first.read_text()))
        L += ["", f"Blind benchmark, first run (frozen): precision {fm['precision']} %, coverage {fm['coverage']} %, "
                  f"unanswerable declined {fm['negatives_declined']} / {fm['negatives']}, wrong answers released {fm['wrong_released']}."]

    L += ["", "## Calibration and selective answering", "",
          f"Expected calibration error (10 bins, released answers): **{e}**. Area under the risk-coverage curve: **{aurc}** "
          "(lower is better). Charts: `risk_coverage.png`, `reliability.png`.", "",
          "| Confidence bin | Answers | Mean confidence | Accuracy |", "| --- | --- | --- | --- |"]
    L += [f"| {lo:.1f}-{hi:.1f} | {n} | {c} | {a} |" for lo, hi, n, c, a in cal_table]

    L += ["", "## By modality (all sets)", "", "| Modality | Answerable | Precision | Coverage | Unanswerable declined |", "| --- | --- | --- | --- | --- |"]
    for mod in sorted({r["modality"] for r in rows}):
        m = metrics([r for r in rows if r["modality"] == mod])
        L.append(f"| {mod} | {m['answerable']} | {m['precision']} % | {m['coverage']} % | {m['negatives_declined']} / {m['negatives']} |")

    L += ["", "## Blind benchmark by question type", "", "| Type | Questions | Correct |", "| --- | --- | --- |"]
    for t in sorted({r["type"] for r in rows if r["set"] == "benchmark"}):
        sub = [r for r in rows if r["set"] == "benchmark" and r["type"] == t]
        L.append(f"| {t} | {len(sub)} | {sum(r['correct'] for r in sub)} |")

    L += ["", "## Ablation study (all sets)", "",
          "| Variant | Precision | Coverage | Unanswerable declined | Wrong answers released | AURC |", "| --- | --- | --- | --- | --- | --- |"]
    m = metrics(rows)
    L.append(f"| Full system | {m['precision']} % | {m['coverage']} % | {m['negatives_declined']} / {m['negatives']} | {m['wrong_released']} | {aurc} |")
    for name, ar in ablation_rows.items():
        m = metrics(ar)
        L.append(f"| {name} | {m['precision']} % | {m['coverage']} % | {m['negatives_declined']} / {m['negatives']} | "
                 f"{m['wrong_released']} | {risk_coverage(ar)[1]} |")
    mb = metrics(b0_rows)
    L.append(f"| B0 BM25 top-1, always answers | {mb['precision']} % | 100.0 % | 0 / {mb['negatives']} | {mb['wrong_released']} | - |")

    L += ["", "## Questions not answered correctly", ""]
    for r in rows:
        if not r["correct"]:
            L.append(f"- {r['id']} [{r['set']}, {r['type'] or r['kind']}] {r['status']}: {r['q']} -> {r['answer'][:140]}")
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()

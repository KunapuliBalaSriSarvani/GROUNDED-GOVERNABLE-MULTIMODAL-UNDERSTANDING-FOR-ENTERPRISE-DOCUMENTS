"""Scale test: query latency and ingestion time as a workspace grows to hundreds of documents.

Generates realistic policy/contract/report text documents (about 2-3 pages each), ingests them, then times
questions whose answer sits in one specific document among all of them.
    python evaluation/scale_test.py --sizes 50 200 500 1000
"""
import argparse, os, random, statistics, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ["MMQA_DATA_DIR"] = tempfile.mkdtemp(prefix="scale_")
os.environ["MMQA_SKIP_DOTENV"] = "1"
os.environ["MMQA_SEMANTIC"] = "off"
os.environ.pop("LLM_API_KEY", None)
sys.path.insert(0, str(ROOT / "backend"))
from app import storage                                   # noqa: E402
from app.ingestion.pipeline import ingest_file            # noqa: E402
from app.reasoning.pipeline import QueryPipeline          # noqa: E402
from app.reasoning.providers import EvidenceSynthesisProvider  # noqa: E402
from app.schemas import QueryRequest                      # noqa: E402

TOPICS = ["travel", "procurement", "leave", "security", "onboarding", "expense", "vendor", "safety", "training",
          "data retention", "remote work", "incident", "asset", "payroll", "quality", "maintenance"]
CITIES = ["Pune", "Chennai", "Hyderabad", "Kochi", "Jaipur", "Indore", "Nagpur", "Mysuru", "Vizag", "Surat"]


def make_doc(i: int, rnd: random.Random) -> tuple[str, str, dict]:
    topic = rnd.choice(TOPICS)
    code = f"POL-{i:04d}"
    city = rnd.choice(CITIES)
    facts = {"days": rnd.randint(3, 90), "amount": rnd.randint(5, 900) * 100, "approver": rnd.choice(
        ["Regional Director", "Plant Head", "Chief Risk Officer", "HR Business Partner", "Site Manager"])}
    paras = [f"# {topic.title()} policy {code} ({city} site)",
             f"This policy governs {topic} at the {city} site. It applies to all permanent and contract staff.",
             f"## Approval\nRequests under policy {code} must be approved by the {facts['approver']}.",
             f"## Limits\nThe maximum amount under policy {code} is {facts['amount']:,} INR per request.",
             f"## Timelines\nRecords for policy {code} must be filed within {facts['days']} days."]
    filler = ["Managers review compliance every quarter and report exceptions to the audit committee.",
              "Employees should keep supporting documents for internal and statutory audits.",
              "Exceptions require a written justification and are logged in the exceptions register.",
              "The policy owner reviews this document annually and publishes changes on the intranet.",
              "Training on this policy is part of the induction programme for new joiners.",
              "Breaches are handled under the disciplinary procedure after an investigation."]
    for k in range(rnd.randint(18, 30)):
        paras.append(f"## Section {k + 3}\n" + " ".join(rnd.sample(filler, 3)))
    return f"{code}_{topic.replace(' ', '_')}.md", "\n\n".join(paras), dict(facts, code=code)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 200, 500])
    a = ap.parse_args()
    storage.init_db()
    rnd = random.Random(7)
    pipe = QueryPipeline(EvidenceSynthesisProvider())
    docs, made = [], 0
    print("| Documents | Evidence units | Ingest per doc | First question (cold index) | Query p50 | Query p95 | Correct |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for n in sorted(a.sizes):
        t0, before = time.time(), made
        while made < n:
            name, text, facts = make_doc(made, rnd)
            d = ingest_file(name, text.encode(), "scale_user")
            docs.append((d, facts))
            made += 1
        ing = (time.time() - t0) / max(1, made - before)
        units = sum(d.evidence_unit_count for d, _ in docs)
        t = time.time()
        pipe.answer(QueryRequest(query="Who approves travel requests?"), "scale_user")
        cold = (time.time() - t) * 1000
        lat, ok = [], 0
        sample = rnd.sample(docs, 20)
        for d, f in sample:
            for q, gold in [(f"Who must approve requests under policy {f['code']}?", f["approver"]),
                            (f"What is the maximum amount under policy {f['code']}?", f"{f['amount']:,}"),
                            (f"Within how many days must records for policy {f['code']} be filed?", f"{f['days']} days")]:
                t = time.time()
                r = pipe.answer(QueryRequest(query=q), "scale_user")
                lat.append((time.time() - t) * 1000)
                ok += gold in r.answer_text
        print(f"| {n} | {units:,} | {ing * 1000:.0f} ms | {cold:.0f} ms | {statistics.median(lat):.0f} ms | "
              f"{sorted(lat)[int(len(lat) * .95) - 1]:.0f} ms | {ok} / {len(lat)} |", flush=True)


if __name__ == "__main__":
    main()

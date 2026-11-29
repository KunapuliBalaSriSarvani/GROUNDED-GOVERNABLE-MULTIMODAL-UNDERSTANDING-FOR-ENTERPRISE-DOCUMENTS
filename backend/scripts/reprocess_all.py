"""Re-extract evidence for every document with the current processors (run after upgrading the app).

    python backend/scripts/reprocess_all.py                      # local install
    docker compose exec app python backend/scripts/reprocess_all.py

Files, document ids, workspaces and the audit log are kept; only the extracted evidence is rebuilt.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import storage                                   # noqa: E402
from app.ingestion.pipeline import process_document       # noqa: E402

storage.init_db()
docs = [d for s in ("ready", "failed", "processing") for d in storage.documents_with_status(s)]
for i, d in enumerate(docs, 1):
    storage.delete_evidence_for_document(d.document_id)
    d.status, d.processing_error, d.evidence_unit_count = "processing", None, 0
    storage.save_document(d)
    r = process_document(d.document_id)
    print(f"[{i}/{len(docs)}] {d.filename}: {r.status if r else 'deleted'} ({r.evidence_unit_count if r else 0} units)")

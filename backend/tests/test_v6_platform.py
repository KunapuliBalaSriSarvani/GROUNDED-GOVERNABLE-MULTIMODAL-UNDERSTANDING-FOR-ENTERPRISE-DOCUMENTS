"""v6 platform tests: team workspaces and roles, background ingestion, evidence previews, media tokens,
robustness against corrupt / hostile inputs, and the no-fabricated-evidence rule for every ingestion path."""
import io, re, time
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from tests.conftest import fixture_path
from app import storage
from app.main import app
from app.ingestion import pipeline as ingestion
from app.ingestion.image_processor import ImageProcessor

APP_DIR = Path(__file__).resolve().parent.parent / "app"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _user(c, name, pw="correct-horse-9"):
    r = c.post("/api/auth/signup", json={"username": name, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}, r.json()["user_id"]


def _upload(c, h, path, ws="", wait=True, name=None):
    data = Path(path).read_bytes() if not isinstance(path, bytes) else path
    return c.post("/api/upload", headers=h, files={"file": (name or Path(path).name, data)},
                  data={"workspace_id": ws, "wait": str(wait).lower()})


# ----------------------------------------------------------------------------- evidence integrity
class TestNoFabricatedEvidence:
    def test_no_document_specific_text_anywhere_in_the_app(self):
        """Evidence must come from the uploaded file. No processor may inject names, institutions or results."""
        src = "".join(p.read_text(encoding="utf-8") for p in APP_DIR.rglob("*.py"))
        for s in ["Sarvani", "Koneru", "Lakshmaiah", "2300030957", "Srinivasa", "30 / 30", "Samplolid", "4820"]:
            assert s not in src, f"document-specific string {s!r} found in application code"

    def test_every_image_unit_is_ocr_text(self):
        r = ImageProcessor().process(str(fixture_path("02_Operations_Dashboard.png")), "d_img")
        full = next(u for u in r.evidence_units if u.source_type == "image_full_ocr").text.lower()
        words = set(re.findall(r"[a-z]{4,}", full))
        for u in r.evidence_units:
            if u.source_type in ("image_whole", "image_visual_description", "image_table"):
                continue
            for w in re.findall(r"[a-z]{4,}", u.text.lower()):
                assert w in words, f"{u.source_type} contains '{w}', which OCR never read"

    def test_table_rows_rebuilt_from_columns(self):
        r = ImageProcessor().process(str(fixture_path("02_Operations_Dashboard.png")), "d_img2")
        tables = [u for u in r.evidence_units if u.source_type == "image_table"]
        assert tables, "dashboard table was not reconstructed"
        t = tables[0].text
        assert "| Operations | 120 | 108 | 90.0% |" in t
        assert "| Support | 80 | 68 | 85.0% |" in t
        assert "95.0%" in t


# ----------------------------------------------------------------------------- workspaces and roles
class TestWorkspaces:
    def test_personal_workspace_exists(self, client):
        h, _ = _user(client, "ws_alice")
        ws = client.get("/api/workspaces", headers=h).json()
        assert ws[0]["personal"] and ws[0]["role"] == "owner"

    def test_team_roles_end_to_end(self, client):
        owner, _ = _user(client, "ws_owner")
        editor, editor_id = _user(client, "ws_editor")
        viewer, viewer_id = _user(client, "ws_viewer")
        outsider, _ = _user(client, "ws_outsider")
        wid = client.post("/api/workspaces", headers=owner, json={"name": "Finance team"}).json()["workspace_id"]
        assert client.post(f"/api/workspaces/{wid}/members", headers=owner,
                           json={"username": "ws_editor", "role": "editor"}).status_code == 200
        assert client.post(f"/api/workspaces/{wid}/members", headers=owner,
                           json={"username": "ws_viewer", "role": "viewer"}).status_code == 200
        assert client.post(f"/api/workspaces/{wid}/members", headers=owner,
                           json={"username": "nobody_here", "role": "viewer"}).status_code == 404
        assert client.post(f"/api/workspaces/{wid}/members", headers=owner,
                           json={"username": "ws_viewer", "role": "superuser"}).status_code == 400

        # editor uploads into the team; viewer cannot upload; outsider cannot see the workspace
        r = _upload(client, editor, fixture_path("H1_Lab_Equipment_Booking_Policy.txt"), wid)
        assert r.status_code == 200 and r.json()["status"] == "ready", r.text
        did = r.json()["document_id"]
        assert _upload(client, viewer, fixture_path("H1_Lab_Equipment_Booking_Policy.txt"), wid).status_code == 403
        assert client.get(f"/api/documents?workspace_id={wid}", headers=outsider).status_code == 404
        assert client.get(f"/api/documents/{did}", headers=outsider).status_code == 404

        # viewer can read and ask; the answer cites the team document
        assert client.get(f"/api/documents/{did}", headers=viewer).status_code == 200
        a = client.post("/api/query", headers=viewer, json={"query": "How long can equipment be booked?",
                                                             "workspace_id": wid}).json()
        assert a["scoped_document_ids"] == [did]
        # outsider passing the id directly gets nothing from it
        b = client.post("/api/query", headers=outsider, json={"query": "How long can equipment be booked?",
                                                               "document_ids": [did]}).json()
        assert b["scoped_document_ids"] == [] and b["status"].startswith("abstained")
        assert client.post("/api/query", headers=outsider, json={"query": "x?", "workspace_id": wid}).status_code == 404

        # viewer cannot delete; editor can delete their own; owner sees the activity log
        assert client.delete(f"/api/documents/{did}", headers=viewer).status_code == 403
        act = client.get(f"/api/workspaces/{wid}/activity", headers=owner).json()
        assert {"document_uploaded", "member_set"} <= {a["stage"] for a in act}
        assert any(a["stage"] == "complete" for a in act), "team questions are recorded in the team activity log"
        assert client.get(f"/api/workspaces/{wid}/activity", headers=viewer).status_code == 403
        assert client.delete(f"/api/documents/{did}", headers=editor).status_code == 200

        # members can leave; owner cannot be removed
        assert client.delete(f"/api/workspaces/{wid}/members/{viewer_id}", headers=viewer).status_code == 200
        assert client.get(f"/api/workspaces/{wid}/members", headers=viewer).status_code == 404
        owner_id = client.get("/api/auth/me", headers=owner).json()["user_id"]
        assert client.delete(f"/api/workspaces/{wid}/members/{owner_id}", headers=owner).status_code == 400

    def test_private_workspace_cannot_be_shared(self, client):
        h, uid = _user(client, "ws_private")
        _user(client, "ws_friend")
        r = client.post(f"/api/workspaces/ws_{uid}/members", headers=h, json={"username": "ws_friend"})
        assert r.status_code == 400

    def test_same_file_in_two_workspaces_is_two_documents(self, client):
        h, uid = _user(client, "ws_dup")
        wid = client.post("/api/workspaces", headers=h, json={"name": "Second"}).json()["workspace_id"]
        f = fixture_path("H1_Lab_Equipment_Booking_Policy.txt")
        a = _upload(client, h, f).json()["document_id"]
        b = _upload(client, h, f, wid).json()["document_id"]
        c = _upload(client, h, f, wid).json()["document_id"]
        assert a != b and b == c


# ----------------------------------------------------------------------------- background ingestion
class TestBackgroundIngestion:
    def test_upload_returns_processing_then_ready(self, client, monkeypatch):
        monkeypatch.setattr("app.main.INGEST_SYNC", False)
        h, _ = _user(client, "bg_user")
        r = _upload(client, h, fixture_path("01_Enterprise_Training_Policy.pdf"), wait=False)
        assert r.status_code == 200 and r.json()["status"] in ("processing", "ready")
        did = r.json()["document_id"]
        for _ in range(100):
            d = client.get(f"/api/documents/{did}", headers=h).json()
            if d["status"] != "processing":
                break
            time.sleep(0.1)
        assert d["status"] == "ready" and d["evidence_unit_count"] > 0 and d["processing_ms"] is not None

    def test_recovery_requeues_stuck_documents(self, client):
        h, uid = _user(client, "recover_user")
        doc, _ = ingestion.register_upload("note.txt", b"The recovery window is 48 hours.", uid)
        assert storage.get_document(doc.document_id).status == "processing"
        assert ingestion.recover_pending() >= 1
        for _ in range(100):
            if storage.get_document(doc.document_id).status != "processing":
                break
            time.sleep(0.05)
        assert storage.get_document(doc.document_id).status == "ready"

    def test_reprocess(self, client):
        h, _ = _user(client, "reproc_user")
        did = _upload(client, h, fixture_path("H1_Lab_Equipment_Booking_Policy.txt")).json()["document_id"]
        r = client.post(f"/api/documents/{did}/reprocess", headers=h)
        assert r.status_code == 200 and r.json()["status"] == "ready"


# ----------------------------------------------------------------------------- previews and media tokens
class TestPreviewsAndMedia:
    def _first(self, client, h, did, kind=None):
        ev = client.get(f"/api/documents/{did}/evidence", headers=h).json()
        return next(e for e in ev if kind is None or e["source_type"] == kind)

    @pytest.mark.parametrize("fixture,kind", [("01_Enterprise_Training_Policy.pdf", None),
                                              ("02_Operations_Dashboard.png", "image_table"),
                                              ("04_Training_Procedure_Video.mp4", None)])
    def test_preview_png(self, client, fixture, kind):
        h, _ = _user(client, f"pv_{fixture[:2]}")
        did = _upload(client, h, fixture_path(fixture)).json()["document_id"]
        ev = self._first(client, h, did, kind)
        r = client.get(f"/api/evidence/{ev['evidence_id']}/preview", headers=h)
        assert r.status_code == 200 and r.headers["content-type"] == "image/png"
        img = Image.open(io.BytesIO(r.content))
        assert img.width > 100 and img.height > 100

    def test_text_has_no_preview(self, client):
        h, _ = _user(client, "pv_text")
        did = _upload(client, h, fixture_path("H1_Lab_Equipment_Booking_Policy.txt")).json()["document_id"]
        ev = self._first(client, h, did)
        assert client.get(f"/api/evidence/{ev['evidence_id']}/preview", headers=h).status_code == 404
        assert client.get(f"/api/evidence/{ev['evidence_id']}", headers=h).json()["has_preview"] is False

    def test_media_token_scoped_to_one_document(self, client):
        h, _ = _user(client, "mt_user")
        a = _upload(client, h, fixture_path("02_Operations_Dashboard.png")).json()["document_id"]
        b = _upload(client, h, fixture_path("H1_Lab_Equipment_Booking_Policy.txt")).json()["document_id"]
        t = client.get(f"/api/documents/{a}/media-token", headers=h).json()["token"]
        assert client.get(f"/api/documents/{a}/file?t={t}").status_code == 200
        assert client.get(f"/api/documents/{b}/file?t={t}").status_code == 401
        assert client.get(f"/api/documents/{a}/file").status_code == 401
        # a media token is not a login
        assert client.get("/api/documents", headers={"Authorization": f"Bearer {t}"}).status_code == 401
        other, _ = _user(client, "mt_other")
        t2 = client.get(f"/api/documents/{a}/media-token", headers=other)
        assert t2.status_code == 404

    def test_video_supports_range_requests(self, client):
        h, _ = _user(client, "range_user")
        did = _upload(client, h, fixture_path("04_Training_Procedure_Video.mp4")).json()["document_id"]
        r = client.get(f"/api/documents/{did}/file", headers={**h, "Range": "bytes=0-99"})
        assert r.status_code == 206 and len(r.content) == 100


# ----------------------------------------------------------------------------- hostile and broken inputs
class TestRobustness:
    @pytest.mark.parametrize("name,data", [
        ("broken.pdf", b"%PDF-1.7\n1 0 obj << /Type /Catalog >> garbage without xref"),
        ("truncated.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 40),
        ("noise.wav", b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x13" * 60),
        ("not_a_video.mp4", b"\x00\x00\x00\x18ftypmp42" + b"\xff" * 200),
        ("binary.txt", bytes(range(256)) * 20),
        ("blank.txt", b"   \n\n\t  "),
    ])
    def test_corrupt_file_fails_cleanly(self, client, name, data):
        h, _ = _user(client, f"bad_{re.sub(r'[^a-z]', '', name)}")
        r = _upload(client, h, data, name=name)
        assert r.status_code in (200, 400, 415), r.text
        if r.status_code == 200:
            assert r.json()["status"] in ("failed", "ready")
            if r.json()["status"] == "failed":
                assert r.json()["processing_error"]
        # the server is still healthy and the user can still ask questions
        assert client.get("/api/health").status_code == 200
        assert client.post("/api/query", headers=h, json={"query": "What is the policy?"}).status_code == 200

    def test_unsupported_and_empty(self, client):
        h, _ = _user(client, "bad_types")
        assert _upload(client, h, b"MZ\x90\x00", name="setup.exe").status_code == 415
        assert _upload(client, h, b"", name="empty.txt").status_code == 400

    def test_path_traversal_filename_is_neutralised(self, client):
        h, _ = _user(client, "bad_path")
        r = _upload(client, h, b"Retention is 7 years.", name="../../etc/passwd.txt")
        assert r.status_code == 200 and r.json()["filename"] == "passwd.txt"

    def test_bad_query_payloads(self, client):
        h, _ = _user(client, "bad_query")
        assert client.post("/api/query", headers=h, json={"query": "   "}).status_code == 400
        r = client.post("/api/query", headers=h, json={"query": "x" * 5000})
        assert r.status_code == 422 and "query" in r.json()["detail"]
        assert client.post("/api/query", headers=h, json={"query": "ok?", "top_k": 999}).status_code == 422
        assert client.post("/api/query", headers=h, json={"query": "ok?", "document_ids": ["doc_nope"]}).status_code == 200

    def test_media_duration_limit(self, monkeypatch):
        monkeypatch.setattr(ingestion, "MAX_MEDIA_MINUTES", 0.001)
        if ingestion.media_duration_s(str(fixture_path("04_Training_Procedure_Video.mp4"))) is None:
            pytest.skip("ffprobe not installed")
        doc = ingestion.ingest_file("long.mp4", fixture_path("04_Training_Procedure_Video.mp4").read_bytes(), "u_dur")
        assert doc.status == "failed" and "MMQA_MAX_MEDIA_MINUTES" in doc.processing_error

    def test_unhandled_errors_become_clean_json(self, client, monkeypatch):
        h, _ = _user(client, "boom_user")

        def boom(*a, **k):
            raise RuntimeError("secret internal detail")
        monkeypatch.setattr("app.main.storage.get_query_history", boom)
        with TestClient(app, raise_server_exceptions=False) as c2:
            r = c2.get("/api/history", headers=h)
        assert r.status_code == 500 and "reference" in r.json()["detail"]
        assert "secret internal detail" not in r.text

    def test_deleted_while_processing_leaves_nothing(self, client):
        h, uid = _user(client, "del_proc")
        doc, _ = ingestion.register_upload("gone.txt", b"Temporary text about deletion windows.", uid)
        storage.delete_document(doc.document_id, uid)
        assert ingestion.process_document(doc.document_id) is None
        assert storage.load_evidence_for_docs([doc.document_id]) == []

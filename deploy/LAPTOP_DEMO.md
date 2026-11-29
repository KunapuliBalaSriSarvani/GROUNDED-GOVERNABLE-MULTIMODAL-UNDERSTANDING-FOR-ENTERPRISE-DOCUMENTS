# Demo from a laptop with a public HTTPS link (free, no account)

Use this for a review or a viva when the cloud server is not set up yet.

## Windows (no Docker)
```powershell
cd AIML-35\backend
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt
python scripts\fetch_models.py           # optional: semantic layer (~125 MB, once)
uvicorn app.main:app --app-dir . --port 8000
```
Tesseract must be installed (UB Mannheim build) and FFmpeg must be on PATH. `/api/health` reports both.

## With Docker (any OS)
```bash
cp .env.example .env    # add JWT_SECRET (see the file)
docker compose up -d --build
```

## Public link
Install `cloudflared` (winget install Cloudflare.cloudflared · brew install cloudflared · or the .deb), then run:
```bash
cloudflared tunnel --url http://localhost:8000
```
It prints a `https://<random>.trycloudflare.com` URL that anyone can open while the laptop is on.

Quick tunnels are meant for testing: the URL changes on every start, and there is no uptime guarantee. For a
permanent address, use `ORACLE_FREE_TIER.md`.

## Before the demo
- Set `MMQA_ENABLE_DEMO=true` in `.env` if reviewers should get a one-click demo workspace.
- Upload the sample files from `backend/tests/fixtures/` and `evaluation/benchmark/docs/` beforehand.
- Open **System** to show which components are on (OCR, speech, dense retrieval, NLI).

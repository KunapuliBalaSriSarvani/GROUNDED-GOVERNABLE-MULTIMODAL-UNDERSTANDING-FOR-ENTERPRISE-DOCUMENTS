# AIML-35 · Grounded Document Intelligence

Ask questions about your organisation's PDFs, scanned forms, dashboards, meeting recordings and training videos —
and get answers that **quote the exact source** (page and region, image area, or time stamp), are **checked claim by
claim before release**, and **say "not in the documents" instead of guessing**. Every answer is logged in a
**tamper-evident audit trail** you can export for reviewers.

Built for small and mid-sized organisations — compliance, HR, operations, training, audit — that need answers they
can defend, without sending confidential files to a third party.

| | |
| --- | --- |
| Files | PDF (digital and scanned), PNG/JPEG, WAV/MP3/M4A, MP4, TXT/Markdown |
| Answers | Located citations · claim-level verification · relevance check · five-state confidence gate |
| Governance | Per-user isolation · permanent deletion · hash-chained audit log · CSV/JSON verification records |
| Runs on | One CPU server (no GPU). Optional free LLM through any OpenAI-compatible API |

## How an answer is produced

```
upload ──► detect type ──► text / PDF / image (OCR) / audio (Whisper) / video (frames + OCR + audio)
                                    │
                         evidence units with exact locations (page+box, pixel region, time span, frame)
                                    │
question ──► intent ──► scoped retrieval (BM25 + TF-IDF, rank fusion) over the documents YOU selected
                                    │
              draft claims, each quoting its evidence (local engine, or LLM restricted to quotes)
                                    │
              verify each claim:  quote found in source? · words/numbers supported? · answers the question?
                                    │
              gate:  answered · answered (low confidence) · abstained: no evidence / low confidence / conflicting
                                    │
              answer + citations ──► history + hash-chained audit entry
```

Question types handled without any document-specific rules:

* **Facts** — "How often is refresher training required?" → the sentence that says so, with page and region.
* **Full text / transcript** — "Give me the text of the audio file" → the transcript in reading order.
* **Summary** — "Summarise this document" → its most central sentences, each quoted and cited.
* **Tables and dashboards** — "Which team has the most pending items?" → computed from the table row, ties reported.
* **Image regions** — "What is shown in the top-right of the dashboard?" → text located in that area.
* **Pages** — "Which page has the emergency contacts?" → page number with the quoted line.
* **Several questions at once** — "What is the purpose? What is the policy ID?" → answered separately.
* **Unanswerable** — "What is the training budget for 2035?" → declined, naming the words the documents never mention.

## Quick start (local)

Prerequisites: Python 3.11–3.12, [Tesseract OCR](https://github.com/tesseract-ocr/tesseract), FFmpeg.

```bash
# Windows: winget install UB-Mannheim.TesseractOCR Gyan.FFmpeg    macOS: brew install tesseract ffmpeg
# Ubuntu:  sudo apt install tesseract-ocr ffmpeg
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
cp .env.example .env                                 # optional: add a free LLM key
uvicorn app.main:app --app-dir backend --reload --port 8000
```

Open <http://localhost:8000>, create an account, upload files, tick the documents to search and ask.

## Deploy (Railway, recommended)

Railway builds the included `Dockerfile` straight from GitHub, keeps documents on a persistent volume and scales
the server up to 8 GB RAM on the Hobby plan.

1. Push this repository to GitHub (public or private).
2. On [railway.com](https://railway.com) → **New Project → Deploy from GitHub repo** → pick the repo.
3. Service → **Settings → Volumes → Add volume**, mount path **`/data`**.
4. Service → **Variables**:
   * `JWT_SECRET` = 64 random hex characters (`python -c "import secrets; print(secrets.token_hex(32))"`)
   * optional `LLM_API_KEY` (+ `LLM_MODEL`, `LLM_BASE_URL`) — see below
5. **Settings → Networking → Generate domain**. Health check: `/api/health`.
6. Every `git push` to the default branch redeploys automatically.

Memory: 1 GB is enough for documents and the `base` speech model; give 2 GB for long recordings or `WHISPER_MODEL=small`.
If the volume reports permission errors, add the variable `RAILWAY_RUN_UID=0`.

**Any other host** (VPS, on-premises, Render, Fly.io, Azure/AWS container services): the same image runs anywhere
Docker runs — `docker compose up -d` with the included `docker-compose.yml`. Mount a persistent volume at `/data`.

## Optional: free LLM drafting with governance

Without a key, the local engine answers by quoting the best sentences — fully offline. With a key, an LLM drafts
the answer, but **only as claims that quote the retrieved evidence**:

* claims whose quote is not found in the cited evidence are dropped before verification;
* the remaining claims pass the same entailment, relevance and confidence checks as local answers;
* the text shown is rebuilt from surviving claims, so no unquoted sentence reaches the user;
* table/value/region questions stay deterministic; errors or rate limits fall back to the local engine.

| Provider | `LLM_BASE_URL` | `LLM_MODEL` (check the provider's current list) |
| --- | --- | --- |
| Google Gemini (free key: aistudio.google.com) | `https://generativelanguage.googleapis.com/v1beta/openai/` | `gemini-flash-latest` |
| Groq (free tier) | `https://api.groq.com/openai/v1` | `llama-3.3-70b-versatile` |
| Local Ollama (no data leaves the server) | `http://localhost:11434/v1` | e.g. `llama3.1` |

> Data notice for clients: free API tiers may use submitted text to improve the provider's products. For
> confidential documents use the local engine (default), a paid tier with a no-training agreement, or Ollama.

## Configuration

All settings are environment variables; see [`.env.example`](.env.example). The important ones:

| Variable | Default | Purpose |
| --- | --- | --- |
| `MMQA_ENV` | `development` (`production` in Docker) | Production refuses to start without `JWT_SECRET` |
| `JWT_SECRET` | random per install (dev) | Signs session tokens (32+ characters in production) |
| `MMQA_DATA_DIR` | `./data` (`/data` in Docker) | Documents, SQLite database, audit log |
| `LLM_API_KEY` / `LLM_MODEL` / `LLM_BASE_URL` | unset | Optional LLM drafting |
| `WHISPER_MODEL` | `base` | Speech model: `tiny`, `base`, `small` |
| `MMQA_MAX_UPLOAD_MB` | `200` | Upload size limit |
| `MMQA_RATE_LIMIT_*_PER_MIN` | 10 / 20 / 60 | Sign-in, upload and query limits per IP |
| `MMQA_ENABLE_DEMO` | `false` | Shared demo workspace button |

## Governance and security

* **Isolation** — every query, file and audit read is filtered by the signed-in user; other users' documents
  return 404.
* **Deletion** — removes the file, its evidence and its record; optionally also the saved answers that used it.
* **Audit trail** — each query stores retrieved evidence, claims, scores, gate decision, provider and latency. Rows
  are SHA-256 hash-chained; **Audit History → Verify audit chain** (or `GET /api/audit/verify`) detects edits.
* **Verification records** — `GET /api/history/export?format=csv|json` (buttons in Audit History).
* **Accounts** — bcrypt password hashes, minimum 8 characters, signed JWTs with expiry, per-IP rate limits,
  security headers, no default or demo credentials.

Known limits: single server process (SQLite); English-centric OCR and speech; the verifier is lexical, so a correct
paraphrase may be scored lower than a quote; no single sign-on yet.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/api/auth/signup`, `/api/auth/login` | Create account / sign in (returns bearer token) |
| POST | `/api/upload` | Upload and process one file |
| POST | `/api/query` | `{"query": "...", "document_ids": [...]}` → answer, claims, citations, status |
| GET | `/api/documents`, `/api/documents/{id}`, `/api/documents/{id}/evidence`, `/api/documents/{id}/file` | Library |
| DELETE | `/api/documents/{id}?purge_history=true` | Permanent deletion |
| GET | `/api/history`, `/api/history/export?format=csv\|json` | Saved answers / verification records |
| GET | `/api/audit/{query_id}`, `/api/audit/verify` | Audit trail of one query / chain integrity |
| GET | `/api/dashboard`, `/api/health`, `/api/config` | Status |

Interactive documentation: `/docs` on a running server.

## Tests and evaluation

```bash
pip install -r backend/requirements-dev.txt
cd backend && pytest -q                      # 71 tests; speech tests skip without Whisper weights / Windows TTS
cd .. && python evaluation/run_evaluation.py # writes evaluation/results/summary.md
```

Results of v5.0.0 (local engine, 2-vCPU Linux, no GPU):

| Set | Precision when answering | Coverage | Unanswerable declined | Baseline B0 (top BM25 passage) |
| --- | --- | --- | --- | --- |
| Fixture: policy PDF, dashboard image, meeting transcript, procedure video (24 + 4 questions) | 95.2 % (20/21) | 87.5 % | 4 / 4 | 62.5 %, declines none |
| Held-out policy document (10 + 3 questions) | 100 % (10/10) | 100 % | 3 / 3 | answers all 3 unanswerable |

Median query time ≈ 5 ms. Fixture documents are synthetic and small; the held-out set is small too — treat these
as regression checks, not a benchmark. The previous release (v4.2.0) scored 83.3 % precision and declined only 2 of 6
held-out unanswerable questions; its answers relied partly on hard-coded rules, all removed in v5.

## Project

B.Tech capstone AIML-35, Department of Computer Science and Engineering, Koneru Lakshmaiah Education Foundation.
Team: Kunapuli Bala Sri Sarvani, Tanneru Sutej, Aramalla Jayanth Reddy, Indemandala Pavani.
Guide: Dr. D. Srinivasa Rao.

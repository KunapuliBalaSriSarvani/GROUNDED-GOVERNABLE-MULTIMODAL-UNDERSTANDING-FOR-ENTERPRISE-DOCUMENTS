# Groundwork — answers your documents can prove

**AIML-35 · Grounded, Governable Multimodal Understanding for Enterprise Documents** (KL University capstone, v6.1)

Ask questions about your organisation's PDFs, scanned forms, dashboards, meeting recordings and training videos.
Every answer:
- **quotes the exact source** (a PDF page with the passage outlined, an image region, a video frame, or a moment
  in a recording);
- is **checked claim by claim before release**;
- says **"not in the documents"** instead of guessing;
- is written to a **tamper-evident audit log** that teams can export for reviewers.

| | |
| --- | --- |
| Formats | PDF (digital and scanned), Word (.docx), Excel (.xlsx), PowerPoint (.pptx), PNG/JPEG (OCR with table rebuilding), WAV/MP3/M4A (speech-to-text), MP4/MOV (frames + soundtrack), TXT/Markdown/CSV |
| Scale | 1,000 documents (28,000 passages): 0.31 s per question (p50), cached index per document |
| Answers | Located citations with a source viewer · claim-level verification · relevance check · five-state confidence gate |
| Teams | Private and team workspaces · owner/admin/editor/viewer roles · workspace activity log |
| Governance | Hash-chained audit log with one-click verification · CSV/JSON verification records · permanent deletion |
| Runs on | One CPU server, no GPU. Free hosting guide included. An LLM (Gemini free tier or any OpenAI-compatible API) and semantic models are optional. |

![Ask page](docs/screenshots/ask.png)

## Results (blind benchmark, 52 questions frozen before the first run)

| | Precision | Coverage | Unanswerable declined | p95 latency |
| --- | --- | --- | --- | --- |
| First run (primary, unbiased) | 87.1 % | 79.5 % | 11 / 13 | 12 ms |
| v6.0.0 after general fixes (optimistic) | 97.2 % | 92.3 % | 13 / 13 | 12 ms |
| BM25 top-1 baseline | 74.0 % | 100 % | 0 / 13 | – |

Method, ablations, calibration and every error: [docs/EVALUATION.md](docs/EVALUATION.md). To reproduce:
`python evaluation/run_evaluation.py`.

## Quick start

**Docker (any OS):**
```bash
cp .env.example .env
python3 -c "import secrets; print('JWT_SECRET=' + secrets.token_hex(32))" >> .env
docker compose up -d --build          # http://localhost:8000
```

**Without Docker** (Python 3.11–3.12 with [Tesseract](https://github.com/tesseract-ocr/tesseract) and FFmpeg installed):
```bash
cd backend
pip install -r requirements.txt
python scripts/fetch_models.py        # optional: semantic layer, about 125 MB
uvicorn app.main:app --app-dir . --port 8000
```
Open http://localhost:8000, create an account, upload files from `samples/`, `backend/tests/fixtures/` or
`evaluation/benchmark/docs/` and ask.

## Deploy for free
- **Permanent site:** Oracle Cloud Always Free ARM VM + Docker Compose + Cloudflare Tunnel →
  [deploy/ORACLE_FREE_TIER.md](deploy/ORACLE_FREE_TIER.md)
- **Demo from a laptop with a public link:** [deploy/LAPTOP_DEMO.md](deploy/LAPTOP_DEMO.md)
- **Why not GitHub Pages, Netlify, Vercel or Railway, and why Docker:** [docs/TECH_DECISIONS.md](docs/TECH_DECISIONS.md)

## Documentation
| | |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components, release rules, data model, failure handling |
| [docs/TECH_DECISIONS.md](docs/TECH_DECISIONS.md) | Each choice in the recommended stack, hosting, Docker |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Benchmarks, metrics, ablations, limitations |
| [docs/VIVA_FAQ.md](docs/VIVA_FAQ.md) | Short answers to likely review questions |
| [docs/CHANGELOG.md](docs/CHANGELOG.md) | What changed in v6 and what was kept |
| `/docs` on a running server | Interactive API reference (OpenAPI) |

## Configuration
All settings are environment variables, documented in [.env.example](.env.example). The most used:

| Variable | Default | Purpose |
| --- | --- | --- |
| `JWT_SECRET` | random file in dev | Required in production (32+ characters) |
| `LLM_API_KEY`, `LLM_MODEL` | empty | Optional LLM drafting; claims must still quote the evidence |
| `MMQA_SEMANTIC` | `auto` | Dense retrieval + NLI when the models are present |
| `MMQA_VISION` | `off` | AI image descriptions (flagged, never counted as verified) |
| `MMQA_MAX_UPLOAD_MB` / `MMQA_MAX_MEDIA_MINUTES` | 200 / 60 | Upload limits |
| `MMQA_ENABLE_DEMO` | `false` | One-click demo workspace on the sign-in page |

## Development
```bash
pip install -r backend/requirements-dev.txt
cd backend && pytest -q                  # 128 tests: ingestion, Office formats, answering, roles, robustness, cache
python ../evaluation/run_evaluation.py   # benchmarks, ablations, charts
```
After upgrading an existing installation, rebuild the extracted evidence with
`python backend/scripts/reprocess_all.py`.

## Team
Kunapuli Bala Sri Sarvani (2300030957) · Tanneru Sutej (2300031934) · Aramalla Jayanth Reddy (2300033175) ·
Indemandala Pavani (2300033668). Guide: Dr. D. Srinivasa Rao. Department of CSE, KL University.

## License
Academic project. Add a license (for example MIT, or a proprietary licence for commercial use) before distribution.

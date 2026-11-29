# Technology decisions

This file explains each technology choice and how each item in the architecture report's recommended stack
was handled. Every choice rests on one of three reasons:

1. it serves the project's thesis (answers must be grounded, verified and auditable);
2. it runs on a CPU-only server that costs nothing;
3. it keeps working when an optional part is missing.

## 1. The stack recommended in the architecture report

| Layer | Report recommended | Decision | Why |
| --- | --- | --- | --- |
| Backend API | FastAPI | **Kept** | Typed request validation, async, automatic OpenAPI docs at `/docs`. |
| Frontend | React (Vite) + Tailwind | **Not adopted. The UI is plain HTML, CSS and JS in one file, served by the API.** | No build step, no Node toolchain on the server, nothing to keep in version sync. The UI needs about ten screens. A React rewrite would add risk and no capability. The same file also deploys to GitHub Pages. |
| Layout parsing | Docling | **Not adopted. pdfplumber is used, with page boxes, tables and section headings.** | Docling pulls in PyTorch and layout models of several hundred MB, plus slow CPU start-up. pdfplumber already returns word-level boxes and tables, which is what the evidence viewer needs. Docling stays the documented upgrade path for complex scanned layouts. |
| OCR | Tesseract or PaddleOCR | **Tesseract kept and improved** | v6 adds a cleaned and upscaled OCR pass, rebuilds table rows from word positions, re-reads skipped cells, and pairs KPI-card labels with their values. PaddleOCR needs PaddlePaddle, which is heavy and has weak ARM support. |
| Speech-to-text | faster-whisper | **Kept** | CPU int8 inference with segment timestamps. The model is baked into the Docker image. |
| Vision-language reasoning | Gemini Flash (free tier) | **Optional, and governed** | 1. Any OpenAI-compatible endpoint can draft answers, but every claim must carry a quote that is found in the evidence, or it is dropped. 2. Image descriptions (`MMQA_VISION=on`) are stored as AI-generated evidence. Their claims are capped below the answer threshold, so they are never shown as verified fact. 3. Without a key, the local extractive engine answers. |
| Embeddings | sentence-transformers (MiniLM / BGE-small) | **Adopted as BGE-small-en-v1.5 in ONNX** (`MMQA_SEMANTIC`) | The same model on onnxruntime, without PyTorch, gives a much smaller image. Vectors are cached in SQLite and fused with BM25 and TF-IDF by reciprocal rank. If the model is missing, the lexical engine is used. |
| Vector store | Qdrant or Chroma | **Not adopted. Vectors are stored in SQLite.** | A workspace holds thousands of evidence units, not millions, so brute-force cosine on numpy takes milliseconds. Leaving out a second database removes a service to run, back up and secure. Qdrant is the documented path past about 10^6 units. |
| NLI verification | DeBERTa-v3 NLI cross-encoder | **Adopted as nli-deberta-v3-xsmall in ONNX** | Runs per claim on CPU. A contradiction vetoes the claim. Entailment is blended with the lexical score. The relevance check stays in front of it, because NLI alone can pass a claim that is true but off-topic (the "deceptive grounding" risk the report cites). |
| Metadata and audit store | SQLite, then Postgres | **SQLite (WAL) kept** | One file, transactional, and easy to back up with `sqlite3 .backup`. The hash-chained audit log lives there. Postgres is only needed for several app servers. |
| Visual page retrieval | ColPali / ColQwen | **Not adopted** | Needs a GPU. The report itself lists it as a stretch module. |
| Demo exposure | Cloudflare Tunnel | **Adopted** | See section 2. |

## 2. Hosting: why not GitHub Pages, Netlify, Vercel or Railway?

The app is not a static website. Each upload runs Tesseract and FFmpeg, which are system programs, and Whisper
on audio. Each of these can take minutes. Documents, the database and the audit log must persist across
restarts. That rules out:

- **GitHub Pages and Netlify static hosting.** They serve HTML, CSS and JS only. GitHub's documentation states that
  Pages [does not support server-side languages such as Python](https://docs.github.com/en/pages/getting-started-with-github-pages/about-github-pages).
  The web client can still be hosted there: `.github/workflows/pages.yml` publishes it and points it at your API.
- **Vercel functions.**
  - Hobby functions have a [300 s maximum duration](https://vercel.com/docs/functions/limitations),
    which is too short to transcribe a long recording.
  - Python bundles are capped at 500 MB uncompressed.
  - Functions run on an ephemeral filesystem, so uploaded documents would not persist.
- **Render free.** Free web services [spin down after 15 minutes without traffic](https://render.com/docs/free)
  and have an [ephemeral filesystem](https://render.com/docs/faq). Uploaded documents and the SQLite database
  would be lost.
- **Railway.**
  - The [free plan gives $1 of usage a month for services that sleep when idle](https://docs.railway.com/pricing/free-plan).
    Always-on service needs the Hobby plan at $5 a month.
  - v5 shipped a `railway.json`. It has been removed in v6.

**Chosen: Oracle Cloud Always Free (ARM VM) + Docker Compose + Cloudflare Tunnel**, which costs nothing:

- **The VM.** The Ampere A1 allowance is now **2 OCPUs and 12 GB of memory**
  ([Oracle reduced it from 4 OCPUs and 24 GB in 2026](https://www.linuxtoday.com/blog/oracle-quietly-cuts-free-tier-ampere-a1-resources-in-half/)).
  That is still far more than the app needs (about 1.5 GB with all models loaded). The disk persists, and the
  machine does not sleep.
- **The tunnel.** [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/)
  makes an outbound-only connection, so the VM opens no inbound ports and gets HTTPS on your domain.
- **For a demo from a laptop**, `cloudflared tunnel --url http://localhost:8000` gives a temporary public URL.
  See `deploy/LAPTOP_DEMO.md`.

## 3. Why Docker?

The app depends on system binaries (Tesseract and its language data, FFmpeg) and on model files, not just Python
packages. Docker fixes them all in one image:

- **The same build everywhere.** The image that passes CI is the one that runs on Oracle, on a laptop or on a
  client's server: `docker compose up -d`.
- **Models baked in.** Whisper and the ONNX models are downloaded at build time, so the first upload does not wait.
- **Safer to run.** It runs as an unprivileged user, and the only writable path is the `/data` volume.
- **Built for both x86-64 and ARM64**, so it also runs on the Oracle Ampere VM.
- **Easy to sell.** A client's IT team can run the product on their own server and keep documents in-house.
  For enterprises this is often a hard requirement.

Docker is not required for development: `pip install -r backend/requirements.txt` and `uvicorn` work as before.

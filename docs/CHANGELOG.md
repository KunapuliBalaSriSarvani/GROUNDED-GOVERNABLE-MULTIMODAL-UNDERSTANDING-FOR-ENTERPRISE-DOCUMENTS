# Changelog

## v6.1.0
- **Word, Excel and PowerPoint support.**
  - Word: paragraphs under their headings, tables, headers/footers, OCR of embedded pictures.
  - Excel: every sheet as tables, located by sheet name and row range.
  - PowerPoint: slide text, tables, speaker notes, OCR of pictures, located by slide number.
  - Old .doc/.xls/.ppt files are refused with an instruction to use Save As.
- **Faster search over large libraries.** A cached search index per document replaces rebuilding the whole index
  for every question. Scores are identical to before (tested against rank_bm25 and scikit-learn). At 1,000
  documents a question takes 0.31 s instead of about 3 s. The index is built in the background after a restart.
- **Each answer shows where it came from.**
  - Numbered markers link each sentence to its source.
  - An "Answer source" line names the file and location, with "found in N of M searched documents".
  - The Audit page and CSV export list only the documents the answer quotes; before, they listed every
    searched document.
- **Several questions in one message.**
  - Each question gets its own answer and source.
  - Questions the documents cannot answer are listed as "Not answered" with the reason; before, they were
    dropped silently.
  - An answer map shows which documents each answer comes from.
- **Fixes.**
  - A file-name word in one question ("remote work") no longer narrows the search for the other questions in
    the same message.
  - "Highest X" no longer falls back to an unrelated number when no table column matches X.
- 128 tests.

## v6.0.0
v6 builds on v5 and changes no working behaviour. The retriever, entailment scorer, text, PDF, audio and video
processors, audit chain and APIs from v5 remain. All 69 earlier tests still pass; there are 116 tests in total.

### Product
- **Team workspaces with roles** (owner, admin, editor, viewer). Each user also has a private workspace, and the
  workspace switcher is in the sidebar.
- **Workspace activity log**: uploads, deletions, membership changes and questions.
- **Background processing.**
  - Uploads return at once, and the UI shows live status.
  - Unfinished jobs resume after a restart.
  - Failed documents can be retried.
  - Recording length is limited by `MMQA_MAX_MEDIA_MINUTES`.
- **Source viewer.** Opens the PDF page with the cited box outlined, the image region, the video frame, or the
  audio or video seeked to the cited time.
- **Short-lived media links** for file and preview URLs.
- **New web client.** Sign-in page that explains the product; conversation-style Ask page; "How this was
  checked" claim breakdown; copy answer with sources; audit records; team management; system status;
  mobile layout.

### Fixes
- **Fabricated evidence removed.** The image processor carried over from v4 and v5 injected fixed text when certain keywords appeared:
  the team names, the university, poster sections and "30/30 tests". Any image containing the word "team"
  received the project team list as evidence. All of it is gone. Every image evidence unit now holds only text
  OCR read, and a test enforces this across the whole app.
- **Library "View" button.** It opened files without authentication (HTTP 401); it now uses a media token.
- **Evidence inspector.** It always showed "location unknown"; it now shows each unit's location.

### Answering engine
These are general rules with tests; see `docs/EVALUATION.md`.
- **Image tables rebuilt** from word positions, with cell re-reading and KPI label–value pairing.
- **Table cell lookup**, for example "completion rate of IT" → IT row, Rate column.
- **Business synonyms** for common enterprise terms, used one-to-one; time units answer duration questions.
- **Stricter refusals**:
  - the focus attribute must be present ("the PRICE of …");
  - answers must add information beyond the question's own words;
  - numbers and codes named in the question must exist in the documents;
  - Markdown headings are never answers.
- **Correct column for superlatives**: "highest completion RATE" uses the Rate column; "most PENDING employees"
  uses the Pending column.

### Optional semantic layer (`MMQA_SEMANTIC`, `MMQA_VISION`)
- BGE-small dense retrieval with RRF fusion.
- DeBERTa NLI contradiction veto. Both run as ONNX on CPU and fall back to the lexical engine.
- AI image descriptions, flagged and capped below the answer threshold.

### Evaluation
- Blind benchmark (52 questions, first run frozen).
- ECE, risk-coverage and AURC.
- Latency p50/p95 over 30 runs.
- Ablations and charts.

### Deployment
- Oracle Always Free + Docker Compose + Cloudflare Tunnel guide.
- Laptop quick-tunnel guide.
- GitHub Pages workflow for the web client.
- Non-root multi-architecture image.
- Backup script and reprocess script.
- `railway.json` removed.

## v5.0.0
- Generic grounded answering replaced hard-coded answer templates.
- Relevance gate, intent router, governed LLM option.
- Hash-chained audit log with export.
- Hardened authentication.

## v4.x
- First complete multimodal pipeline (the capstone report version).

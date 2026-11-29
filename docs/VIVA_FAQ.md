# Viva and review questions: short answers with where to point

**1. What problem does this solve?**
Enterprises keep knowledge in PDFs, scans, dashboards, recorded meetings and training videos. Asking a chatbot
about them is risky: it may answer confidently without evidence. This system:
- answers only from the selected documents;
- shows the exact page, region or timestamp of the source;
- declines when the documents do not prove the answer;
- keeps a tamper-evident record of every answer.

**2. What is new compared with ordinary RAG?**
Four things:
- Verification is **online**, per claim, before release, not an offline evaluation step.
- Claims are checked for **relevance**: a true sentence that does not answer the question is rejected. NLI alone
  misses this ("deceptive grounding").
- **One evidence model across five modalities**, each with precise locations.
- A **governance trail**: a hash-chained audit log, workspace roles and exportable verification records.
See `docs/ARCHITECTURE.md`, "Release rules".

**3. How do you stop hallucination?**
Every released sentence must pass all four checks:
- it cites evidence in scope;
- its quote exists in that evidence;
- it is entailed by the evidence;
- it answers the question.
Questions whose key terms, numbers or codes are absent from the documents are declined before retrieval. With
the LLM option, the model only drafts quoted claims. Unquoted text is discarded and the answer is rebuilt from
the claims that pass.

**4. Why not just use GPT or Gemini?**
You can: set `LLM_API_KEY`. The governance layer stays in front of it. Without a key the local engine still works,
so the product has no hard dependency on a paid API and keeps documents on-premises.

**5. What are the results?**
The blind benchmark had 52 questions, frozen before the first run.
- First run: precision 87.1%, coverage 79.5%, 11 of 13 unanswerable questions declined.
- After general fixes: 97.2% precision, 92.3% coverage, 13 of 13 declined. This number is optimistic, and we
  say so.
- The BM25 baseline answers everything at 74% precision and declines none of the 20 unanswerable questions.
- p95 latency is 12 ms.
See `docs/EVALUATION.md`.

**6. Isn't tuning after seeing the benchmark cheating?**
That is why the first-run result is frozen in `benchmark_first_run.json` and reported as the primary number. The
fixes are general rules, each with a unit test on different documents. A new blind set is needed for the next
unbiased estimate.

**7. Which component matters most? (ablations)**
- Removing the out-of-scope check lets 3 more unanswerable questions through.
- Removing claim verification makes confidence meaningless: AURC rises from 0.0004 to about 0.03.
- Removing the business synonyms costs about 5 points of coverage.
- The relevance check matters most for LLM drafts. Extractive drafts are quotes, so it changes less there.
See the ablation table in `evaluation/results/summary.md`.

**8. How is confidence computed? Is it calibrated?**
Claim score = entailment × (0.4 + 0.6 × relevance), averaged over claims. With NLI on, entailment is half lexical
and half NLI.
- Thresholds: τL = 0.25 (below it, abstain) and τH = 0.55 (below it, show with a warning).
- ECE is 0.22 because the system is under-confident: released answers above 0.6 confidence were all correct.
- AURC 0.0004 shows that the ranking is good. Calibration needs a larger labelled set (future work).

**9. How do images work without a vision model?**
- Tesseract OCR runs on a cleaned, upscaled copy.
- Words are regrouped into visual rows and columns, which rebuilds tables. Skipped cells are re-read; for
  example, "IT" was missed by full-page OCR.
- KPI-card labels are paired with the numbers under them.
- Region questions ("top-right") use pixel boxes.
- An optional vision model can add a description. It is stored as AI-generated and never counted as verified.

**10. Audio and video?**
- Audio: faster-whisper segments with timestamps. Sentences cut across segments are re-joined. Citations seek
  the player to the moment.
- Video: keyframes are OCR'd and the soundtrack transcribed. Citations show the exact frame.

**11. Security?**
- bcrypt passwords and signed JWTs.
- Role checks on every document access.
- Short-lived per-document media tokens for `<img>`, `<video>` and `<audio>` (a media token is never accepted
  as a login).
- Rate limits, security headers and filename sanitisation.
- No secrets in the repository; production requires a 32-character secret.
- Clean JSON errors with no stack traces.
- A non-root Docker user.

**12. What if the server crashes during processing?**
Uploads are stored first, then processed by a background pool. On start-up, documents left `processing` are
re-queued (`recover_pending`). Failures become readable statuses with a Retry button.

**13. Can the audit log be tampered with?**
Each entry stores the SHA-256 of its content plus the previous entry's hash. `/api/audit/verify` recomputes the
whole chain and reports the first altered or removed entry. Deleting a document can purge saved answers, but the
audit chain is never rewritten.

**14. Why SQLite and not Postgres or Qdrant?**
- A workspace holds thousands of evidence units, not millions. Brute-force cosine search takes milliseconds.
- One file is easy to back up and restore.
- Postgres and Qdrant are the upgrade path when several app servers or more than about 10^6 units are needed.
See `docs/TECH_DECISIONS.md`.

**15. Why didn't you use React, Docling or ColPali as the architecture report suggested?**
Each decision is in `docs/TECH_DECISIONS.md`, section 1:
- React: no capability gain over the single-file UI.
- Docling: a PyTorch-heavy image for little gain on digital PDFs.
- ColPali: needs a GPU.

**16. Where is it hosted, and what does it cost?**
- Oracle Cloud Always Free ARM VM (2 OCPU / 12 GB), Docker Compose and Cloudflare Tunnel, for ₹0 a month.
- GitHub Pages, Netlify and Vercel cannot run Tesseract, FFmpeg or Whisper, or keep files.
See `deploy/ORACLE_FREE_TIER.md`.

**17. How would a company use it?**
1. Create a team workspace and invite colleagues as viewers or editors.
2. Upload policies, contracts, dashboards, recorded trainings and meetings.
3. Staff ask questions and get answers with sources.
4. Compliance exports the verification records (CSV or JSON) for audits.
It runs on the company's own server via Docker, so documents never leave.

**18. What are the limitations?**
- Paraphrases whose key words do not appear are declined. This is safe but lowers coverage; the semantic layer
  targets it.
- Handwriting and complex scanned layouts are limited by Tesseract.
- Benchmark documents are synthetic.
- It has not been tested at very large scale.
- Calibration is conservative.

**19. Future work**
- A larger human-annotated benchmark, including real scanned documents.
- Calibrated confidence (isotonic or conformal).
- Docling for complex layouts.
- Multilingual support (Telugu and Hindi OCR and ASR).
- SSO/SAML for enterprises.
- Postgres and an object store for multi-server deployments.

**20. What did each team member build?**
(Fill in before the viva: ingestion, retrieval and verification, frontend and UX, evaluation and paper.)
